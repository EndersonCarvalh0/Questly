"""Componentes de estudo que compartilham o estado da sessão Streamlit."""
from datetime import date, timedelta

import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

import src.biblioteca as biblioteca
from src.acesso import menu_conta
from src.database import banco_habilitado
from src.estudo import (
    corrigir, diagnostico, gabarito, pdf_texto, quiz_da_mensagem, recomendar,
    texto_das_questoes, texto_plano,
)
from src.memory import GERAL, Memoria


def perfil():
    return st.session_state.conta


def nome():
    aluno = st.session_state.get("aluno")
    if not aluno:
        return ""
    return aluno.nome.split()[0] if aluno.nome else aluno.usuario.replace("_", " ").title()


def preferencias():
    aluno = st.session_state.get("aluno")
    return aluno.preferencias if aluno else {}


def _abrir(chaves, historico=None):
    estado = st.session_state
    estado.selecao = biblioteca.abrir(perfil(), chaves) if chaves else None
    estado.upload_id = estado.get("upload_id", 0) + 1
    estado.historico_leitura = historico
    st.rerun()


def lateral():
    with st.sidebar:
        st.markdown("## Questly")
        menu_conta()
        if st.button("Conversa geral", icon=":material/forum:", width="stretch"):
            _abrir([])
        if not banco_habilitado():
            return
        estado = st.session_state
        try:
            itens = biblioteca.listar(perfil())
            conversas = Memoria(perfil(), GERAL).conversas()
            st.markdown("#### Biblioteca")
            if itens:
                chaves = st.multiselect("Estudar um ou mais PDFs", list(itens),
                                        format_func=lambda k: f"{itens[k]} · {k[:5]}")
                if st.button("Abrir seleção", disabled=not chaves, width="stretch"):
                    _abrir(chaves)
                if chaves:
                    with st.popover("Remover da biblioteca"):
                        st.caption("Apaga os arquivos e vetores selecionados. Preserva histórico e notas.")
                        if st.button("Confirmar remoção"):
                            for chave in chaves:
                                biblioteca.remover(perfil(), chave)
                            _abrir([])
            else:
                st.caption("Salve um material para voltar a ele sem fazer outro envio.")
            st.markdown("#### Conversas")
            for chave, arquivo in conversas:
                if chave == GERAL:
                    continue
                if st.button(arquivo, key=f"historico_{chave}", width="stretch"):
                    if chave == estado.pdf_sha256:
                        continue
                    if chave in itens:
                        _abrir([chave])
                    else:
                        _abrir([], historico=(chave, arquivo))
        except (SQLAlchemyError, ValueError):
            st.caption("Biblioteca indisponível. Confira a conexão e execute as migrações.")


def arquivo_estudo():
    estado = st.session_state
    with st.expander("Material de estudo", expanded=False, icon=":material/attach_file:"):
        arquivo = st.file_uploader("PDF de aula · opcional", type="pdf",
                                   key=f"pdf_estudo_{estado.get('upload_id', 0)}")
        if arquivo is not None:
            estado.selecao = None
            if banco_habilitado():
                st.caption("Salvar inclui o PDF completo e os vetores no MariaDB deste perfil.")
                if st.button("Salvar na biblioteca", icon=":material/bookmark_add:"):
                    try:
                        with st.spinner("Preparando a busca no material..."):
                            chave = biblioteca.salvar(perfil(), arquivo)
                            _abrir([chave])
                    except SQLAlchemyError:
                        st.error("Falha ao salvar. Confira o banco e o limite de tamanho do arquivo.")
                    except Exception:
                        st.error("Não consegui indexar o material. Confira o PDF e o modelo de embeddings.")
        elif estado.get("selecao"):
            arquivo = estado.selecao
            st.write(arquivo.name)
        st.caption("Use Conversa geral na lateral para estudar sem anexos.")
    return arquivo


def registrar(resultado, memoria):
    estado = st.session_state
    anterior = next((r for r in do_material() if r["id"] == resultado["id"]), None)
    if anterior:
        return anterior
    if memoria:
        try:
            resultado = memoria.registrar(resultado)
        except (SQLAlchemyError, ValueError):
            memoria = None
            estado.chat_banco_erro = "Não consegui salvar a nota."
    if memoria is None and banco_habilitado():
        estado.notas_pendentes[resultado["id"]] = (estado.pdf_sha256, resultado)
    estado.resultados.append({**resultado, "escopo": estado.pdf_sha256})
    estado.resultados.sort(key=lambda r: r["data"])
    return resultado


def carregar_resultados(memoria):
    estado = st.session_state
    # Ao reconectar, o identificador original impede que uma gravação incerta duplique a nota.
    for identificador, (escopo, resultado) in list(estado.notas_pendentes.items()):
        Memoria(memoria.perfil, escopo).registrar(resultado)
        del estado.notas_pendentes[identificador]
    estado.resultados = memoria.resultados(todos=True)


def do_material():
    e = st.session_state
    return [r for r in e.resultados if r["escopo"] == e.pdf_sha256]


def _texto_fora_do_quiz(item, quizzes):
    # Conserva resumos, avisos e outras etapas. As alternativas já aparecem nos campos.
    texto = item["content"]
    inicio = 1
    for bloco in quizzes:
        texto = texto.replace(texto_das_questoes(bloco, inicio), "", 1)
        inicio += len(bloco["questoes"])
    # Instrução presente em mensagens salvas antes dos campos interativos.
    return texto.replace("Envie as letras na ordem das questões ou peça o gabarito.", "").strip()


def _correcao_do_quiz(resultado):
    st.success(f"Resultado · {resultado['acertos']} de {resultado['total']} acertos")
    for i, (q, marcada) in enumerate(zip(resultado["questoes"], resultado["respostas"]), 1):
        certa = q["correta"]
        with st.container(border=True):
            st.markdown(f"**{i}. {q['enunciado']}**")
            if marcada == certa:
                st.markdown(f"**:green[✓ Acertou]** · {'ABCD'[certa]}) {q['alternativas'][certa]}")
            else:
                escolha = f"{'ABCD'[marcada]}) {q['alternativas'][marcada]}" if marcada is not None else "Em branco"
                st.markdown(f"**:red[✗ Sua resposta]** · {escolha}")
                st.markdown(f"**Resposta correta** · {'ABCD'[certa]}) {q['alternativas'][certa]}")
            st.write(q["justificativa"])
            if not resultado.get("livre"):
                st.caption(f"Pág. {q['pagina']} · “{q['evidencia']}”")
    st.write(recomendar(resultado))


def faltam_respostas(respostas):
    faltam = [str(i) for i, r in enumerate(respostas, 1) if r is None]
    if faltam:
        st.warning("Ainda falta responder " + ("à questão " if len(faltam) == 1 else "às questões ")
                   + ", ".join(faltam) + ".")
    return bool(faltam)


def quiz_no_chat(item, memoria):
    blocos = item["recursos"]["quizzes"]
    quiz = quiz_da_mensagem(blocos)
    texto = _texto_fora_do_quiz(item, blocos)
    if texto:
        st.markdown(texto)
    anterior = next((r for r in do_material() if r["id"] == quiz["id"]), None)
    if anterior:
        _correcao_do_quiz(anterior)
        return

    # Um envio por tentativa, com seleção independente para cada questão.
    with st.form(f"quiz_{quiz['id']}", border=False):
        st.caption("Marque uma alternativa por questão. Você pode mudar suas escolhas antes de corrigir.")
        respostas = []
        for i, q in enumerate(quiz["questoes"], 1):
            with st.container(border=True):
                enunciado = f"{i}. {q['enunciado']}"
                st.markdown(f"**{enunciado}**")
                opcoes = [f"{letra}) {alt}" for letra, alt in zip("ABCD", q["alternativas"])]
                escolha = st.radio(enunciado, opcoes, index=None, label_visibility="collapsed",
                                   key=f"quiz_{quiz['id']}_{i}")
                respostas.append(opcoes.index(escolha) if escolha is not None else None)
        enviado = st.form_submit_button("Corrigir respostas", type="primary", icon=":material/check_circle:")
    if enviado and not faltam_respostas(respostas):
        historico = st.session_state.get("historico_leitura")
        arquivo = historico[1] if historico else (st.session_state.pdf_assinatura or ("Conversa geral",))[0]
        registrar(corrigir(quiz, respostas, arquivo[:255]), memoria)
        st.rerun()


def acoes_da_mensagem(item, memoria):
    dados = item.get("recursos") or {}
    if dados.get("alternativo"):
        st.caption("Modelo reserva usado · " + dados["alternativo"])
    for i, (pergunta, resposta) in enumerate(dados.get("cartoes", []), 1):
        with st.expander(f"{i}. {pergunta}"):
            st.markdown(resposta)
    for plano in dados.get("planos", []):
        feitas = []
        with st.container(border=True):
            st.markdown("**Acompanhe seu plano**")
            for i, etapa in enumerate(plano["etapas"]):
                dia = date.fromisoformat(plano["inicio"]) + timedelta(days=etapa["dia"]-1)
                if st.checkbox(f"{dia:%d/%m} · {etapa['tema']} · {etapa['duracao_minutos']} min",
                               value=i in plano["feitas"], key=f"feito_{plano['id']}_{i}"):
                    feitas.append(i)
            if feitas != plano["feitas"]:
                plano["feitas"] = feitas
                if memoria:
                    try:
                        memoria.atualizar_plano(plano["id"], feitas)
                    except (SQLAlchemyError, ValueError):
                        st.warning("Progresso disponível apenas nesta sessão.")
            st.progress(len(feitas)/len(plano["etapas"]), text=f"{len(feitas)} de {len(plano['etapas'])} etapas")
            st.download_button("Baixar plano em PDF", pdf_texto("Questly | Plano", texto_plano(plano)),
                               "plano.pdf", "application/pdf", key=f"pdf_{plano['id']}")
    if dados.get("chamadas") or dados.get("etapas"):
        with st.expander("Ações e consumo"):
            for etapa in dados.get("etapas", []):
                acao = etapa.get("acao", "").replace("_", " ").capitalize()
                detalhes = [etapa.get(c) for c in ("execucao", "consulta", "status") if etapa.get(c)]
                st.text(" · ".join([acao, *detalhes]))
            for chamada in dados.get("chamadas", []):
                st.caption(f"{chamada['modelo']} · {chamada['status']} · {chamada['segundos']} s · "
                           f"{chamada.get('tokens') or '—'} tokens")


def progresso():
    resultados = st.session_state.resultados
    st.subheader("Seu progresso")
    if not resultados:
        st.info("Responda às questões no chat ou corrija um simulado para ver sua evolução.")
        return
    total = sum(r["total"] for r in resultados)
    acertos = sum(r["acertos"] for r in resultados)
    a, b, c = st.columns(3)
    a.metric("Tentativas", len(resultados))
    b.metric("Acertos", f"{acertos}/{total}")
    c.metric("Aproveitamento", f"{acertos/total:.0%}")
    st.markdown("#### Evolução por tentativa")
    st.line_chart({"Tentativa": list(range(1,len(resultados)+1)),
                   "Acertos (%)": [100*r["acertos"]/r["total"] for r in resultados]},
                  x="Tentativa", y="Acertos (%)", color="#168577")
    linhas = []
    for g in diagnostico(resultados):
        linhas.append({"Material": g["ultimo"]["arquivo"], "Tema": g["tema"], "Acertos": f"{g['acertos']}/{g['total']}",
                       "Próximo nível": g["nivel"], "Revisar em": g["dia"].strftime("%d/%m/%Y")})
    st.markdown("#### Calendário de revisões")
    st.table(linhas)
    st.caption("Após uma tentativa abaixo de 80%, revise amanhã. Com acertos consecutivos de 80% "
               "ou mais, o intervalo passa para 3, 7, 14 e até 30 dias.")
    relatorio = [f"{a['Material']} | {a['Tema']} | {a['Acertos']} | Revisar em {a['Revisar em']}" for a in linhas]
    st.download_button("Baixar relatório em PDF", pdf_texto("Questly | Desempenho", "\n".join(relatorio)),
                       "desempenho.pdf", "application/pdf")
    for r in reversed(resultados):
        with st.expander(f"{r['data'][:10]} · {r['arquivo']} · {r['tema']} · {r['acertos']}/{r['total']}"):
            for i, q in enumerate(r["questoes"], 1):
                st.write(f"{i}. {q['enunciado']}")
                st.caption(" · ".join(f"{letra}) {alt}" for letra, alt in zip("ABCD", q["alternativas"])))
            st.markdown(gabarito(r))
