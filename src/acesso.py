"""Telas de acesso e perfil. Nenhum conteúdo de estudo é montado antes da autenticação."""
import time
from urllib.parse import quote

import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from src import contas, correio, recuperacao
from src.agent import carregar_configuracao
from src.database import banco_habilitado

LOGO = '''<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40" aria-hidden="true">
  <rect width="40" height="40" rx="12" fill="#2754cd"/>
  <path d="M7 10q7-1 12 3v18q-5-4-12-3z" fill="#fff"/>
  <path d="M33 10q-7-1-12 3v18q5-4 12-3z" fill="#8de5ef"/>
  <path d="m24 20 2 2 4-5" stroke="#163a99" fill="none" stroke-width="2"/>
</svg>'''

INATIVIDADE = 30 * 60
BANCO_INDISPONIVEL = "Não foi possível acessar as contas. Confira o MariaDB e as migrações do projeto."


def _trocar_conta(conta=None, aviso=None):
    estado = st.session_state
    if estado.get("geracao"):
        estado.geracao["cancelar"].set()
    estado.clear()
    if conta:
        estado.aluno = conta
        estado.conta = conta.perfil
        estado.ultima_atividade = time.monotonic()
    estado.ir_ao_inicio = True
    if aviso:
        estado.aviso_acesso = aviso
    st.rerun()


def _ir(tela):
    st.session_state.tela = tela
    st.session_state.ir_ao_inicio = True
    st.rerun()


def _posicionar_tela():
    if st.session_state.pop("ir_ao_inicio", False):
        # O Streamlit conserva a rolagem do chat ao substituir o conteúdo da página.
        st.html("""
            <script>
            requestAnimationFrame(() => {
                document.querySelector('[data-testid="stMain"]')?.scrollTo({top: 0, behavior: 'instant'});
            });
            </script>
        """, unsafe_allow_javascript=True)


def _preferencias(aluno=None):
    prefs = aluno.preferencias if aluno else {}
    estilos = carregar_configuracao()["estilos"]
    selecao = aluno.estilo if aluno and aluno.estilo in estilos else "simples"
    objetivo = st.text_input("Objetivo de estudo", value=prefs.get("objetivo", ""), max_chars=160,
                             placeholder="Ex. Passar em um concurso público")
    disciplinas = st.text_input("Disciplinas", value=prefs.get("disciplinas", ""), max_chars=160,
                                placeholder="Ex. Português, Direito Administrativo")
    minutos = st.number_input("Minutos disponíveis por dia", min_value=5, max_value=600,
                              value=prefs.get("minutos"), step=1, placeholder="Ex. 40")
    estilo = st.selectbox("Estilo de explicação", list(estilos), index=list(estilos).index(selecao),
                          format_func=lambda k: estilos[k]["nome"], key="estilo_perfil")
    st.caption("O tutor usa esses dados nas sugestões e pode enviar as preferências de estudo ao "
               "modelo de IA para montar planos. Evite incluir dados pessoais nesses campos.")
    return {"objetivo": objetivo, "disciplinas": disciplinas, "minutos": minutos}, estilo


def _credenciais():
    senha = st.text_input("Senha", type="password", autocomplete="new-password", max_chars=256,
                          help="Use uma frase longa e exclusiva.", placeholder="Pelo menos 15 caracteres")
    confirmar = st.text_input("Confirmar senha", type="password", autocomplete="new-password", max_chars=256)
    return senha, confirmar


def _cadastro():
    st.subheader("Crie sua conta")
    with st.form("cadastro", border=False):
        nome = st.text_input("Nome completo", autocomplete="name", max_chars=120)
        usuario = st.text_input("Nome de usuário", autocomplete="username", max_chars=40,
                                placeholder="De 3 a 40 caracteres, sem espaços")
        email = st.text_input("E-mail", autocomplete="email", max_chars=254)
        senha, confirmar = _credenciais()
        with st.expander("Preferências de estudo · opcional"):
            prefs, estilo = _preferencias()
        enviar = st.form_submit_button("Criar conta", type="primary", width="stretch")
    if enviar:
        try:
            _trocar_conta(contas.cadastrar(usuario, nome, email, senha, confirmar, prefs, estilo))
        except ValueError as erro:
            st.error(str(erro))
    if st.button("Já tenho conta", width="stretch"):
        _ir("login")


def _login():
    st.subheader("Entre na sua conta")
    if aviso := st.session_state.pop("aviso_acesso", None):
        st.info(aviso)
    with st.form("acesso", border=False, clear_on_submit=True):
        usuario = st.text_input("E-mail ou usuário", autocomplete="username", max_chars=254)
        senha = st.text_input("Senha", type="password", autocomplete="current-password", max_chars=256)
        entrar = st.form_submit_button("Entrar", type="primary", width="stretch")
    if entrar:
        try:
            _trocar_conta(contas.entrar(usuario, senha))
        except ValueError as erro:
            st.error(str(erro))
    if st.button("Esqueci minha senha", type="tertiary", width="stretch"):
        _ir("recuperar")
    if st.button("Criar uma conta", width="stretch"):
        _ir("cadastro")


def _aviso_email():
    st.info("O envio de e-mails está desativado. O responsável pelo Questly precisa configurar o Gmail.")


def _codigo():
    return st.text_input("Código de 8 dígitos", max_chars=8, autocomplete="one-time-code",
                         placeholder="00000000")


def _recuperar_senha():
    estado = st.session_state
    etapa_codigo = estado.tela == "redefinir"
    st.subheader("Redefina sua senha" if etapa_codigo else "Recupere sua conta")
    if etapa_codigo:
        if estado.pop("pedido_enviado", False):
            st.info("Se houver uma conta com esse e-mail confirmado, você receberá um código. "
                    "Confira também o spam.")
        st.caption("Use o código mais recente. Ele expira em 10 minutos.")
        with st.form("redefinir_senha", border=False, clear_on_submit=True):
            email = st.text_input("E-mail", value=estado.get("email_recuperacao", ""),
                                  autocomplete="email", max_chars=254)
            codigo = _codigo()
            senha = st.text_input("Nova senha", type="password", autocomplete="new-password",
                                  max_chars=256, placeholder="Pelo menos 15 caracteres")
            confirmar = st.text_input("Confirmar nova senha", type="password", autocomplete="new-password",
                                      max_chars=256)
            salvar = st.form_submit_button("Redefinir senha", type="primary", width="stretch")
        if salvar:
            try:
                recuperacao.redefinir_senha(email, codigo, senha, confirmar)
                _trocar_conta(aviso="Senha redefinida. Entre com a nova senha.")
            except ValueError as erro:
                st.error(str(erro))
        if st.button("Solicitar outro código", width="stretch"):
            _ir("recuperar")
    else:
        st.write("Informe o e-mail confirmado em Meu perfil. Você receberá um código para criar uma nova senha.")
        habilitado = correio.configurado()
        if not habilitado:
            _aviso_email()
        with st.form("pedir_codigo", border=False):
            email = st.text_input("E-mail", value=estado.get("email_recuperacao", ""),
                                  autocomplete="email", max_chars=254)
            enviar = st.form_submit_button("Enviar código", type="primary", width="stretch",
                                           disabled=not habilitado)
        if enviar:
            try:
                recuperacao.solicitar_recuperacao(email)
                estado.email_recuperacao = email.strip()
                estado.pedido_enviado = True
                _ir("redefinir")
            except (ValueError, correio.FalhaEnvio) as erro:
                st.error(str(erro))
        st.caption("Aguarde um minuto entre pedidos. Se ainda tem acesso, confirme o endereço em Meu perfil.")
        if st.button("Já tenho um código", width="stretch"):
            _ir("redefinir")
    if st.button("Voltar ao login", type="tertiary", width="stretch"):
        estado.pop("email_recuperacao", None)
        _ir("login")


def _confirmar_email(aluno):
    if aluno.email_confirmado:
        st.caption("E-mail confirmado · recuperação de senha ativada")
        return
    with st.expander("Confirmar e-mail para recuperar a senha", expanded=True):
        st.text(aluno.email)
        if not correio.configurado():
            _aviso_email()
            return
        st.caption("O código vale por 10 minutos. Aguarde um minuto para solicitar outro.")
        if st.button("Enviar código de confirmação"):
            try:
                with st.spinner("Enviando código..."):
                    recuperacao.solicitar_confirmacao(aluno)
                st.success("Código enviado. Confira também o spam.")
            except (ValueError, correio.FalhaEnvio) as erro:
                st.error(str(erro))
        with st.form("confirmar_email", border=False, clear_on_submit=True):
            codigo = _codigo()
            confirmar = st.form_submit_button("Confirmar e-mail")
        if confirmar:
            try:
                recuperacao.confirmar_email(aluno, codigo)
                st.session_state.aviso_perfil = "E-mail confirmado. Você já pode recuperar a senha por e-mail."
                _ir("perfil")
            except ValueError as erro:
                st.error(str(erro))


def _tela_acesso():
    cadastro = st.session_state.get("tela") == "cadastro"
    st.html("""
        <style>
        [data-testid="stMainBlockContainer"] {padding-top: clamp(4.2rem, 9vh, 7rem);}
        .st-key-acesso {padding: clamp(1.15rem, 4vw, 2rem); border-radius: 22px;
            box-shadow: 0 14px 52px rgba(14, 38, 72, .09);}
        .st-key-acesso h3 {padding: .1rem 0 .6rem; font-size: 1.35rem;}
        .st-key-acesso button[kind=primaryFormSubmit] {background: #2754cd; border-color: #2754cd;}
        .st-key-acesso button[kind=primaryFormSubmit]:hover {background: #1b43ae;}
        .st-key-acesso [data-testid="stForm"] > div {gap: .7rem;}
        .questly-logo {display:flex;align-items:center;gap:.7rem;font-size:1.6rem;
            font-weight:750;letter-spacing:-.06rem;}
        </style>
    """)
    with st.container(horizontal_alignment="center"):
        with st.container(width=500 if cadastro else 420, border=True, key="acesso"):
            st.html(f'<div class="questly-logo"><img width="40" height="40" alt="" '
                    f'src="data:image/svg+xml,{quote(LOGO)}">Questly</div>')
            if not banco_habilitado():
                st.error(BANCO_INDISPONIVEL)
            elif st.session_state.get("tela") in ("recuperar", "redefinir"):
                _recuperar_senha()
            elif cadastro:
                _cadastro()
            else:
                _login()


def _perfil(aluno):
    with st.container(horizontal_alignment="center"):
        with st.container(width=660):
            if st.button("Voltar aos estudos", icon=":material/arrow_back:"):
                _ir("estudar")
            st.title("Meu perfil")
            st.html("""<style>
                button[kind=primaryFormSubmit] {background: #2754cd; border-color: #2754cd;}
                button[kind=primaryFormSubmit]:hover {background: #1b43ae;}
            </style>""")
            if aviso := st.session_state.pop("aviso_perfil", None):
                st.success(aviso)
            st.caption(f"Usuário · {aluno.usuario}")
            if aluno.foto:
                st.image(aluno.foto, width=96)
            if not aluno.email:
                st.info("Sua conta continua ativa. Complete o nome e o e-mail para também entrar pelo endereço.")
            else:
                _confirmar_email(aluno)
            with st.form("dados_perfil"):
                nome = st.text_input("Nome completo", value=aluno.nome, max_chars=120)
                email = st.text_input("E-mail", value=aluno.email, max_chars=254)
                imagem = st.file_uploader("Foto de perfil · JPG ou PNG até 2 MB", type=["jpg", "jpeg", "png"], max_upload_size=2,
                                          key=f"foto_{st.session_state.get('edicao_perfil', 0)}")
                remover = bool(aluno.foto) and st.checkbox("Remover foto")
                st.markdown("#### Preferências de estudo")
                prefs, estilo = _preferencias(aluno)
                senha = st.text_input("Confirme sua senha para salvar", type="password", max_chars=256,
                                      key=f"confirmar_perfil_{st.session_state.get('edicao_perfil', 0)}")
                salvar = st.form_submit_button("Salvar alterações", type="primary")
            if salvar:
                try:
                    foto = None if remover else aluno.foto
                    if imagem and not remover:
                        foto = contas.preparar_foto(imagem.getvalue())
                    atualizado = contas.editar(aluno, nome, email, prefs, estilo, foto, senha)
                    st.session_state.aluno = atualizado
                    st.session_state.chat_estilo = estilo
                    st.session_state.edicao_perfil = st.session_state.get("edicao_perfil", 0) + 1
                    st.session_state.aviso_perfil = "Perfil atualizado."
                    _ir("perfil")
                except ValueError as erro:
                    st.error(str(erro))
            with st.expander("Alterar senha"):
                with st.form("alterar_senha", clear_on_submit=True):
                    atual = st.text_input("Senha atual", type="password", max_chars=256)
                    nova = st.text_input("Nova senha", type="password", max_chars=256,
                                         placeholder="Pelo menos 15 caracteres", autocomplete="new-password")
                    confirmar = st.text_input("Confirmar nova senha", type="password", max_chars=256,
                                              autocomplete="new-password")
                    trocar = st.form_submit_button("Alterar senha")
                if trocar:
                    try:
                        st.session_state.aluno = contas.alterar_senha(aluno, atual, nova, confirmar)
                        st.session_state.aviso_perfil = "Senha alterada. As demais sessões foram encerradas."
                        _ir("perfil")
                    except ValueError as erro:
                        st.error(str(erro))
            with st.expander("Excluir minha conta"):
                st.warning("Esta ação exclui permanentemente a conta, os materiais, as conversas, os planos e as notas.")
                with st.form("excluir_conta", clear_on_submit=True):
                    usuario = st.text_input("Digite seu nome de usuário para confirmar")
                    senha = st.text_input("Senha da conta", type="password", max_chars=256)
                    excluir = st.form_submit_button("Excluir conta permanentemente")
                if excluir:
                    try:
                        contas.excluir(aluno, senha, usuario)
                        _trocar_conta(aviso="Conta excluída.")
                    except ValueError as erro:
                        st.error(str(erro))


@st.fragment(run_every=30)
def _verificar_inatividade():
    if time.monotonic() - st.session_state.ultima_atividade >= INATIVIDADE:
        _trocar_conta(aviso="A sessão expirou por inatividade. Entre novamente.")


def exigir_login():
    estado = st.session_state
    try:
        if not estado.get("aluno"):
            _tela_acesso()
            _posicionar_tela()
            st.stop()
        _verificar_inatividade()
        aluno = contas.consultar_sessao(estado.aluno)
        if not aluno:
            _trocar_conta(aviso="A sessão foi encerrada. Entre novamente.")
        estado.aluno = aluno
        estado.ultima_atividade = time.monotonic()
        if estado.get("tela") == "perfil":
            _perfil(aluno)
            _posicionar_tela()
            st.stop()
        estado.pop("ir_ao_inicio", None)
    except (SQLAlchemyError, ValueError):
        st.error(BANCO_INDISPONIVEL)
        if estado.get("aluno") and st.button("Sair da conta"):
            _trocar_conta()
        if st.button("Tentar novamente"):
            st.rerun()
        st.stop()


def menu_conta():
    aluno = st.session_state.get("aluno")
    if not aluno:
        return
    if aluno.foto:
        st.image(aluno.foto, width=56)
    st.write(aluno.nome or aluno.usuario)
    if not aluno.email_confirmado and correio.configurado():
        st.caption("Confirme seu e-mail em Meu perfil para poder recuperar a senha.")
    if st.button("Meu perfil", icon=":material/person:", width="stretch"):
        _ir("perfil")
    if st.button("Sair da conta", icon=":material/logout:", width="stretch"):
        _trocar_conta()
    st.divider()
