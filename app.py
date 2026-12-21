import hashlib
import json
import os
import queue
import threading
import time
from uuid import uuid4

import streamlit as st
from openai import APIStatusError
from sqlalchemy.exc import SQLAlchemyError

# Importe os submódulos pelo caminho completo para que o Streamlit os
# recarregue mesmo quando o pacote src ainda aponta para a versão anterior.
import src.biblioteca as biblioteca
import src.interface as ui
import src.acesso as acesso
from src.estudo import atividade, corrigir, diagnostico, gabarito, normalizar, pdf_texto, recomendar
from src.tutor import saudacao
from src.agent import carregar_configuracao, processar_mensagem
from src.chunking import MODELO_PADRAO, chunk_por_paginas, contar_tokens, get_model
from src.database import banco_habilitado
from src.ingest import contar_paginas, extrair_paginas, validar_texto
from src.memory import GERAL, MAX_MESSAGES, Memoria, adicionar_mensagem, limpar_memoria
from src.llm import (
    monitorar,
    sessao_opencode,
    testar_modelo,
    get_client,
    get_modelo,
    listar_modelos_texto,
    ollama_disponivel,
    usa_ollama_local,
)
from src.pipeline import gerar_simulado
from src.providers import PROVEDORES, ids_modelos, lista_provedores, rotulo_modelo
from src.prompts import prompt_v1, prompt_v2
from src.retrieval import Indice

st.set_page_config(page_title="Questly", page_icon="📄", layout="wide")

# Tradutores podem substituir nós de texto e quebrar as atualizações do React.
# O app já está em português; configure o documento antes de renderizar as abas.
st.html(
    """
    <script>
    (() => {
        const raiz = document.documentElement;
        raiz.lang = "pt-BR";
        raiz.setAttribute("translate", "no");
        raiz.classList.add("notranslate");
        let meta = document.querySelector('meta[name="google"]');
        if (!meta) {
            meta = document.createElement("meta");
            meta.name = "google";
            document.head.appendChild(meta);
        }
        meta.content = "notranslate";
    })();
    </script>
    """,
    unsafe_allow_javascript=True,
)

STATUS_TESTE = {
    "ok": "OK",
    "falhou": "FALHOU",
    "corrigida": "CORRIGIDA",
    "nao_executado": "NÃO EXECUTADO",
}


def init_state():
    for chave, valor in {
        "questoes": [],
        "trechos": [],
        "avisos": [],
        "logs": [],
        "respostas": {},
        "corrigido": False,
        "catalogo": None,
        "catalogo_provedor": None,
        "modelo_usado": None,
        "provedor_usado": None,
        "n_paginas": 0,
        "n_chunks": 0,
        "paginas_filtro": None,
        "pdf_id": 0,
        "pdf_sha256": GERAL,
        "resultados": [],
        "notas_pendentes": {},
        "conversas_locais": {},
        "pdf_assinatura": None,
        "pdf_total_paginas": 0,
        "pdf_erro": None,
        "geracao_id": 0,
        "geracao": None,
        "duracao": None,
        "cancelado": False,
        "erro_geracao": None,
        "descartadas": 0,
        "falhas": [],
        "checagens": [],
        "pdf_bytes": None,
        "chat_index": None,
        "chat_index_pdf_id": None,
        "chat_messages": [],
        "chat_session_id": "ses_" + uuid4().hex,
        "chat_estilo": "simples",
        "chat_banco_id": None,
        "chat_banco_erro": None,
        "chat_anteriores": False,
    }.items():
        st.session_state.setdefault(chave, valor)


def limpar_geracao():
    st.session_state.questoes = []
    st.session_state.trechos = []
    st.session_state.avisos = []
    st.session_state.logs = []
    st.session_state.respostas = {}
    st.session_state.corrigido = False
    st.session_state.modelo_usado = None
    st.session_state.provedor_usado = None
    st.session_state.n_paginas = 0
    st.session_state.n_chunks = 0
    st.session_state.paginas_filtro = None
    st.session_state.geracao = None
    st.session_state.duracao = None
    st.session_state.cancelado = False
    st.session_state.erro_geracao = None
    st.session_state.descartadas = 0
    st.session_state.falhas = []
    st.session_state.checagens = []
    st.session_state.consumo_simulado = {}


def provedor_inicial() -> str:
    env = os.getenv("LLM_PROVIDER", "").strip().lower()
    if env in PROVEDORES:
        return env
    if usa_ollama_local() and ollama_disponivel():
        return "ollama"
    return "nvidia"


def provedores_para_ui() -> list[str]:
    env = os.getenv("LLM_PROVIDER", "").strip().lower()
    ollama_ok = ollama_disponivel()
    return [
        p
        for p in lista_provedores()
        if p != "ollama" or ollama_ok or env == "ollama"
    ]


def modelos_do_provedor(provedor: str) -> list[str]:
    if provedor == "nvidia":
        if usa_ollama_local("nvidia") and ollama_disponivel():
            return ids_modelos("ollama")
    return ids_modelos(provedor)


def _preparar_pdf(arquivo) -> tuple[int, str | None]:
    e = st.session_state
    if arquivo is not None:
        e.historico_leitura = None
    historico = e.get("historico_leitura")
    escopo = historico[0] if historico else GERAL
    assinatura = None if arquivo is None else (
        arquivo.name, getattr(arquivo, "size", 0), getattr(arquivo, "file_id", None)
    )
    if e.pdf_assinatura == assinatura and (arquivo is not None or escopo == e.pdf_sha256):
        return e.pdf_total_paginas, e.pdf_erro
    if e.geracao:
        e.geracao["cancelar"].set()
    limpar_geracao()
    e.conversas_locais[e.pdf_sha256] = e.chat_messages
    e.pdf_id += 1
    e.pdf_assinatura = assinatura
    e.chat_banco_id = e.chat_banco_erro = None
    e.chat_anteriores = False
    e.chat_index = e.chat_index_pdf_id = None
    e.pdf_bytes = e.pdf_erro = None
    e.pdf_total_paginas = 0
    e.pdf_sha256 = escopo
    if arquivo is not None:
        try:
            dados = arquivo.getvalue()
            e.pdf_total_paginas = contar_paginas(dados)
            e.pdf_bytes = dados
            e.pdf_sha256 = (arquivo.file_id if isinstance(arquivo, biblioteca.Arquivo)
                            else hashlib.sha256(dados).hexdigest())
        except Exception:
            e.pdf_erro = "Não consegui ler o PDF. Verifique se o arquivo está protegido ou danificado."
    e.chat_messages = e.conversas_locais.get(e.pdf_sha256, [])
    # Um identificador novo por conversa/contexto e estável durante os turnos.
    e.chat_session_id = "ses_" + uuid4().hex
    return e.pdf_total_paginas, e.pdf_erro


def _controles_filtro(
    total_paginas: int,
    pdf_id: int,
) -> tuple[int | None, int | None, bool, bool]:
    with st.expander("Filtrar páginas (opcional)"):
        st.caption(
            "Sem filtro, o PDF inteiro é usado. O campo Assunto não restringe "
            "páginas; ele apenas direciona a busca dentro do material."
        )
        ativo = st.checkbox(
            "Restringir a um intervalo de páginas",
            value=False,
            key=f"filtro_ativo_{pdf_id}",
        )
        if not ativo:
            st.caption(f"Sem filtro: {total_paginas} páginas serão usadas.")
            return None, None, False, True

        col_inicio, col_fim = st.columns(2)
        inicio = col_inicio.number_input(
            "Página inicial",
            min_value=1,
            max_value=total_paginas,
            value=1,
            key=f"filtro_inicio_{pdf_id}",
        )
        fim = col_fim.number_input(
            "Página final",
            min_value=1,
            max_value=total_paginas,
            value=total_paginas,
            key=f"filtro_fim_{pdf_id}",
        )
        if fim < inicio:
            st.error("A página final deve ser maior ou igual à inicial.")
            return int(inicio), int(fim), True, False
        st.caption(
            f"Serão usadas as páginas {int(inicio)}–{int(fim)} "
            f"de {total_paginas}."
        )
        return int(inicio), int(fim), True, True


def rotulo_provedor(provedor: str) -> str:
    p = PROVEDORES[provedor]
    sufixo = " (experimental)" if p.experimental else ""
    return f"{p.nome} — {p.melhor_para}{sufixo}"


def nome_provedor(provedor: str | None) -> str:
    if not provedor:
        return "NVIDIA (legado)"
    p = PROVEDORES.get(provedor)
    if not p:
        return provedor
    return f"{p.nome} (experimental)" if p.experimental else p.nome


def resumo_geracao() -> str:
    modelo = st.session_state.get("modelo_usado")
    if not modelo:
        return ""
    provedor = st.session_state.get("provedor_usado")
    return f"Provedor: {nome_provedor(provedor)} / Modelo: {modelo}"


def formatar_segundos(valor: float) -> str:
    return f"{valor:.1f} s".replace(".", ",")


def estado_tentativa(checks: list) -> str:
    falhas = [c for c in checks if c.status == "falhou"]
    if falhas:
        return f"falhou em {falhas[0].titulo}"
    if any(c.status == "corrigida" for c in checks):
        return "aprovada com correção de página"
    if any(c.status == "nao_executado" for c in checks):
        return "não concluída"
    return "aprovada"


def markdown_simulado() -> str:
    questoes = st.session_state.questoes
    linhas = ["# Simulado Questly", "", resumo_geracao(), ""]
    filtro = st.session_state.get("paginas_filtro")
    if filtro:
        linhas.extend([f"**Material filtrado:** páginas {filtro[0]}–{filtro[1]}", ""])
    for i, q in enumerate(questoes):
        linhas.append(f"**{i + 1}. {q.enunciado}**")
        linhas.append("")
        for j, alt in enumerate(q.alternativas):
            linhas.append(f"- {'ABCD'[j]}) {alt}")
        linhas.append("")
        linhas.append(
            f"**Gabarito:** {q.letra_correta}) {q.alternativas[q.correta]}"
        )
        linhas.append(f"**Justificativa:** {q.justificativa}")
        linhas.append(f"**Origem:** p. {q.pagina} — evidência: “{q.evidencia}”")
        linhas.append("")
    return "\n".join(linhas)


def exportar_simulado():
    questoes = st.session_state.questoes
    if not questoes:
        return
    provedor = st.session_state.get("provedor_usado")
    dados = {
        "provedor": nome_provedor(provedor),
        "provedor_id": provedor,
        "modelo": st.session_state.get("modelo_usado"),
        "questoes": [q.model_dump() for q in questoes],
    }
    filtro = st.session_state.get("paginas_filtro")
    if filtro:
        dados["paginas_filtro"] = list(filtro)
    col_json, col_md, col_pdf = st.columns(3)
    col_pdf.download_button("Baixar PDF", pdf_texto("Questly | Simulado", markdown_simulado()),
                            "simulado.pdf", "application/pdf", width="stretch")
    col_json.download_button(
        "Baixar JSON",
        data=json.dumps(dados, ensure_ascii=False, indent=2),
        file_name="simulado.json",
        mime="application/json",
        key="download_json",
        width="stretch",
    )
    col_md.download_button(
        "Baixar Markdown",
        data=markdown_simulado(),
        file_name="simulado.md",
        mime="text/markdown",
        key="download_md",
        width="stretch",
    )


def render_questoes():
    questoes = st.session_state.questoes
    st.subheader(f"Simulado ({len(questoes)} questões)")
    st.caption(resumo_geracao())
    filtro = st.session_state.get("paginas_filtro")
    if filtro:
        st.caption(
            f"Material filtrado: páginas {filtro[0]}–{filtro[1]} "
            f"de {st.session_state.get('n_paginas', 0)}."
        )
    for i, q in enumerate(questoes):
        st.markdown(f"**{i + 1}. {q.enunciado}**")
        opcoes = [f"{'ABCD'[j]}) {alt}" for j, alt in enumerate(q.alternativas)]
        escolha = st.radio(
            f"q{i}",
            opcoes,
            index=None,
            disabled=st.session_state.corrigido,
            key=f"resp_{st.session_state.geracao_id}_{i}",
            label_visibility="collapsed",
        )
        st.session_state.respostas[i] = escolha

    estado = st.session_state
    if st.button("Corrigir", type="primary", disabled=estado.corrigido):
        quiz = atividade(questoes, estado.get("tema_simulado", ""), "simulado")
        marcadas = ["ABCD".index(v[0]) if v else None for v in
                    (estado.respostas.get(i) for i in range(len(questoes)))]
        if ui.faltam_respostas(marcadas):
            return
        resultado = corrigir(quiz, marcadas, (estado.pdf_assinatura or ("Simulado",))[0])
        ui.registrar(resultado, None if estado.chat_banco_erro else estado.chat_banco_id)
        estado.sugestao_simulado = recomendar(resultado)
        estado.corrigido = True
        st.rerun()

    if st.session_state.corrigido:
        acertos = 0
        st.divider()
        for i, q in enumerate(questoes):
            escolha = st.session_state.respostas.get(i)
            idx = "ABCD".index(escolha[0]) if escolha else None
            ok = idx == q.correta
            acertos += int(ok)
            icone = "✅" if ok else "❌"
            st.markdown(
                f"{icone} **{i + 1}.** Gabarito: **{q.letra_correta})** "
                f"{q.alternativas[q.correta]}"
            )
            st.caption(f"Justificativa: {q.justificativa}")
            st.caption(f"Origem: p. {q.pagina} — evidência: “{q.evidencia}”")
        st.success(f"Nota: {acertos}/{len(questoes)}")
        st.info(estado.sugestao_simulado)

    st.divider()
    exportar_simulado()


def _finalizar_geracao(sim, pdf_id=None):
    consumo = (st.session_state.geracao or {}).get("consumo", {})
    st.session_state.consumo_simulado = consumo
    st.session_state.questoes = sim.questoes
    st.session_state.trechos = sim.trechos
    st.session_state.avisos = sim.avisos
    st.session_state.logs = sim.logs
    st.session_state.n_paginas = sim.n_paginas
    st.session_state.n_chunks = sim.n_chunks
    st.session_state.paginas_filtro = sim.paginas_filtro
    st.session_state.modelo_usado = consumo.get("alternativo", sim.modelo)
    st.session_state.provedor_usado = sim.provedor
    st.session_state.duracao = sim.duracao
    st.session_state.cancelado = sim.cancelado
    st.session_state.descartadas = sim.descartadas
    st.session_state.erro_geracao = sim.erro_geracao
    st.session_state.falhas = [
        linha for linha in sim.logs if ": ok" not in linha
    ]
    st.session_state.checagens = sim.checagens
    if (
        sim.indice is not None
        and sim.paginas_filtro is None
        and (pdf_id is None or pdf_id == st.session_state.pdf_id)
    ):
        st.session_state.chat_index = sim.indice
        st.session_state.chat_index_pdf_id = st.session_state.pdf_id
        st.session_state.chat_index_avisos = sim.avisos
    st.session_state.geracao_id += 1
    st.session_state.geracao = None


def _finalizar_erro(mensagem: str, duracao: float):
    st.session_state.erro_geracao = mensagem
    st.session_state.duracao = duracao
    st.session_state.cancelado = False
    st.session_state.geracao = None


def _worker_geracao(
    job,
    arquivo_bytes,
    n,
    tema,
    modelo,
    provedor,
    pagina_inicio=None,
    pagina_fim=None,
    indice_precalculado=None,
    avisos_precalculados=None,
):
    fila = job["fila"]
    cancelar = job["cancelar"]
    inicio = time.perf_counter()
    try:
        with (
            sessao_opencode(job.get("session_id", "ses_questia_simulado")),
            monitorar(job.setdefault("consumo", {}), job.get("reserva")),
        ):
            sim = gerar_simulado(
                arquivo_bytes,
                n,
                tema=tema,
                nivel=job.get("nivel", ""),
                modelo=modelo,
                provedor=provedor,
                pagina_inicio=pagina_inicio,
                pagina_fim=pagina_fim,
                progresso=lambda i, total: fila.put(("progresso", i, total)),
                etapa=lambda mensagem: fila.put(("etapa", mensagem)),
                cancelar=cancelar,
                indice_precalculado=indice_precalculado,
                avisos_precalculados=avisos_precalculados,
            )
        fila.put(("ok", sim, job.get("pdf_id")))
    except Exception as e:
        fila.put(("erro", str(e), time.perf_counter() - inicio))


@st.fragment(run_every=0.5)
def _painel_geracao():
    job = st.session_state.get("geracao")
    if not job:
        return

    fila = job["fila"]
    while True:
        try:
            evento = fila.get_nowait()
        except queue.Empty:
            break
        tipo = evento[0]
        if tipo == "etapa":
            job["etapa"] = evento[1]
        elif tipo == "progresso":
            job["progresso"] = (evento[1] + 1) / evento[2]
        elif tipo == "ok":
            pdf_id = evento[2] if len(evento) > 2 else None
            _finalizar_geracao(evento[1], pdf_id)
            st.rerun(scope="app")
            return
        elif tipo == "erro":
            _finalizar_erro(evento[1], evento[2])
            st.rerun(scope="app")
            return

    st.progress(job.get("progresso", 0.0))
    st.caption(job.get("etapa", "Iniciando..."))
    if st.button(
        "Parar geração",
        disabled=job.get("parando", False),
        key=f"parar_geracao_{job['id']}",
    ):
        job["cancelar"].set()
        job["parando"] = True
    if job.get("parando"):
        st.info("Parando após a questão atual...")


def aba_simulado(arquivo, total_paginas, erro_pdf):
    pagina_inicio = None
    pagina_fim = None
    filtro_ativo = False
    filtro_valido = True
    if arquivo is not None and not erro_pdf:
        pagina_inicio, pagina_fim, filtro_ativo, filtro_valido = _controles_filtro(
            total_paginas, st.session_state.pdf_id
        )

    tema = st.text_input("Tema do simulado (opcional)", key=f"tema_{st.session_state.pdf_id}").strip()
    grupos = diagnostico(ui.do_material()) or []
    nivel = next((g["nivel"] for g in grupos if normalizar(g["tema"]) ==
                  normalizar(tema or "Revisão geral")), "")
    if nivel:
        st.caption(f"Nível sugerido pelo último resultado · {nivel}")
    provedor = st.session_state.get("chat_provedor") or provedor_inicial()
    modelo = st.session_state.get("chat_modelo") or get_modelo(provedor)

    try:
        get_client(provedor)
        erro_conexao = None
    except Exception as e:
        erro_conexao = str(e)
    if erro_conexao:
        st.warning(erro_conexao)

    col1, col2 = st.columns([1, 3])
    n = col1.number_input("Questões", min_value=1, max_value=5, value=3)
    gerando = st.session_state.get("geracao") is not None
    gerar = col2.button(
        "Gerar de novo" if st.session_state.questoes else "Gerar questões",
        type="primary",
        disabled=(
            arquivo is None
            or erro_pdf is not None
            or erro_conexao is not None
            or gerando
            or not filtro_valido
        ),
    )

    if gerar and arquivo is not None:
        limpar_geracao()
        indice_precalculado = None
        avisos_precalculados = None
        if not filtro_ativo and st.session_state.get("selecao"):
            try:
                _indice_do_pdf()
            except (SQLAlchemyError, ValueError):
                st.error("Não consegui carregar o índice. Reabra a seleção na biblioteca.")
                return
        if (
            not filtro_ativo
            and st.session_state.get("chat_index_pdf_id") == st.session_state.pdf_id
        ):
            indice_precalculado = st.session_state.get("chat_index")
            avisos_precalculados = st.session_state.get("chat_index_avisos", [])
        st.session_state.tema_simulado = tema
        job = {
            "nivel": nivel,
            "reserva": st.session_state.get("reserva"),
            "session_id": st.session_state.chat_session_id,
            "id": time.time_ns(),
            "pdf_id": st.session_state.pdf_id,
            "fila": queue.Queue(),
            "cancelar": threading.Event(),
            "parando": False,
            "etapa": "Iniciando...",
            "progresso": 0.0,
        }
        st.session_state.geracao = job
        threading.Thread(
            target=_worker_geracao,
            args=(
                job,
                arquivo.getvalue(),
                int(n),
                tema,
                modelo,
                provedor,
                pagina_inicio if filtro_ativo else None,
                pagina_fim if filtro_ativo else None,
                indice_precalculado,
                avisos_precalculados,
            ),
            daemon=True,
        ).start()
        st.rerun(scope="app")

    if st.session_state.get("geracao"):
        _painel_geracao()

    if st.session_state.get("erro_geracao"):
        st.error(st.session_state.erro_geracao)

    if st.session_state.get("falhas"):
        with st.expander("Detalhes das tentativas"):
            for linha in st.session_state.falhas:
                st.code(linha)
    if st.session_state.get("descartadas"):
        st.warning(
            f"{st.session_state.descartadas} questão(ões) descartada(s) após "
            "falharem na validação."
        )

    if st.session_state.questoes:
        ui.acoes_da_mensagem({"recursos": st.session_state.get("consumo_simulado")}, None)
        render_questoes()


def aba_como_funcionou():
    st.subheader("Prompts iniciais")
    st.caption(
        "A versão v2 é usada por padrão. O marcador abaixo representa os trechos "
        "recuperados do PDF; em uma nova tentativa, o Questly também envia o motivo "
        "da rejeição e, na v2, os enunciados já gerados para evitar repetição."
    )
    contexto_exemplo = "[TRECHOS RECUPERADOS DO PDF]"
    for rotulo, montar in (("v2 — padrão", prompt_v2), ("v1", prompt_v1)):
        mensagens = montar(contexto_exemplo)
        st.markdown(f"**Prompt {rotulo}**")
        st.code(
            f"SYSTEM:\n{mensagens[0]['content']}\n\n"
            f"USER:\n{mensagens[1]['content']}",
            language="text",
        )

    if st.session_state.get("modelo_usado"):
        st.caption(resumo_geracao())
    filtro = st.session_state.get("paginas_filtro")
    if filtro:
        st.caption(f"Filtro aplicado: páginas {filtro[0]}–{filtro[1]}.")
    duracao = st.session_state.get("duracao")
    if duracao is not None and st.session_state.get("modelo_usado"):
        if st.session_state.get("cancelado"):
            st.warning(
                "Geração interrompida após "
                f"{len(st.session_state.questoes)} questão(ões)."
            )
            st.metric("Tempo até a interrupção", formatar_segundos(duracao))
        else:
            st.metric("Tempo de geração", formatar_segundos(duracao))
    st.subheader("Trechos recuperados")
    trechos = st.session_state.trechos
    if not trechos:
        st.info("Gere um simulado para ver os trechos recuperados aqui.")
        return
    for t in trechos:
        st.markdown(
            f"**{t.chunk.faixa_paginas}** — score {t.score:.3f} — "
            f"{t.chunk.n_tokens} tokens"
        )
        st.caption(t.chunk.texto[:400] + ("..." if len(t.chunk.texto) > 400 else ""))

    st.divider()
    st.subheader("Testes executados")
    st.caption(
        "Cada tentativa passa pelos testes abaixo. O detalhe aparece apenas "
        "quando o teste falha ou corrige a página."
    )
    st.table(
        [
            {
                "Teste": "Chamada ao LLM",
                "O que verifica": "Se a API respondeu sem erro.",
            },
            {
                "Teste": "Formato JSON",
                "O que verifica": "Se a resposta contém um objeto JSON válido.",
            },
            {
                "Teste": "Estrutura, alternativas e índice",
                "O que verifica": (
                    "Campos obrigatórios, 4 alternativas distintas e índice "
                    "da correta entre 0 e 3."
                ),
            },
            {
                "Teste": "Evidência no contexto",
                "O que verifica": (
                    "Se a evidência aparece literalmente no contexto recuperado."
                ),
            },
            {
                "Teste": "Página da evidência",
                "O que verifica": (
                    "Se a página real do trecho confere; corrige quando necessário."
                ),
            },
        ]
    )
    checagens = st.session_state.get("checagens") or []
    if not checagens:
        st.info("Gere um simulado para ver os testes executados.")
    else:
        grupos: dict[tuple[int, int], list] = {}
        for c in checagens:
            grupos.setdefault((c.questao, c.tentativa), []).append(c)
        for (questao, tentativa), checks in grupos.items():
            estado = estado_tentativa(checks)
            with st.expander(
                f"Q{questao} · Tentativa {tentativa} — {estado}"
            ):
                for c in checks:
                    status = STATUS_TESTE.get(c.status, c.status)
                    linha = f"**{c.titulo}** — {status}"
                    if c.detalhe and c.status != "ok":
                        linha += f": {c.detalhe}"
                    st.markdown(linha)
    if st.session_state.logs:
        with st.expander("Logs técnicos"):
            for linha in st.session_state.logs:
                st.text(linha)
    if st.session_state.avisos:
        st.subheader("Avisos de chunking")
        for a in st.session_state.avisos:
            st.text(a)


def aba_fundamentos():
    st.subheader("Os 5 conteúdos da unidade no Questly")
    n_paginas = st.session_state.get("n_paginas", 0)
    n_chunks = st.session_state.get("n_chunks", 0)
    trechos = st.session_state.get("trechos", [])
    if n_paginas:
        filtro = st.session_state.get("paginas_filtro")
        recorte = (
            f" (filtro: páginas {filtro[0]}–{filtro[1]})" if filtro else ""
        )
        st.caption(
            f"Último processamento: {n_paginas} páginas{recorte}, {n_chunks} chunks, "
            f"{len(trechos)} trechos recuperados."
        )

    st.markdown(
        "**1. Tokenização.** O PDF é extraído página a página, dividido em "
        "frases e contado em tokens pelo tokenizer do modelo de embeddings. "
        "Cada chunk usa até 250 tokens por padrão, abaixo do limite de 512 do "
        "`e5-small`."
    )
    st.markdown(
        "**2. Embeddings.** Cada chunk vira um vetor com o modelo local "
        "`intfloat/multilingual-e5-small`. Usamos os prefixos `passage:` e "
        "`query:`, normalizamos os vetores e medimos similaridade por cosseno."
    )
    st.markdown(
        "**3. Transformer.** O encoder transforma tokens em vetores (é o que o "
        "e5 faz); o decoder gera texto token a token (é o que o LLM faz). A "
        "atenção permite que cada token pese o contexto inteiro."
    )
    st.markdown(
        "**4. Engenharia de prompt.** O prompt v2 pede JSON estrito, 4 "
        "alternativas, evidência literal e página. Se a validação falha, uma "
        "nova tentativa recebe o motivo da rejeição."
    )
    st.markdown(
        "**5. RAG.** O fluxo é: PDF → extração → chunking → embeddings → "
        "recuperação top-k → prompt com os trechos → LLM → validação "
        "determinística. O modelo não recebe o PDF inteiro, só o contexto "
        "recuperado."
    )

    with st.expander("Ver a tokenização de um exemplo"):
        texto = st.text_area(
            "Texto",
            "A fotossíntese ocorre nos cloroplastos, onde a clorofila absorve a luz.",
            key="fund_texto",
        )
        if st.button("Contar tokens", key="fund_botao"):
            model = get_model(MODELO_PADRAO)
            st.write(f"`{contar_tokens(model, texto)}` tokens em `{MODELO_PADRAO}`")
            st.code(" ".join(model.tokenizer.tokenize(texto)))

    if trechos:
        st.markdown("**Scores da última recuperação**")
        for t in trechos:
            st.write(f"{t.chunk.faixa_paginas} — {t.score:.3f}")

    st.markdown("### Onde cada conteúdo aparece no código")
    st.table(
        [
            {"Conteúdo": "Tokenização", "Arquivo": "src/chunking.py"},
            {"Conteúdo": "Embeddings", "Arquivo": "src/embeddings.py"},
            {"Conteúdo": "Transformer", "Arquivo": "src/llm.py"},
            {"Conteúdo": "Engenharia de prompt", "Arquivo": "src/prompts.py"},
            {"Conteúdo": "RAG", "Arquivo": "src/retrieval.py e src/pipeline.py"},
            {"Conteúdo": "Validação", "Arquivo": "src/validate.py"},
        ]
    )


def _indice_do_pdf():
    if st.session_state.get("pdf_bytes") is None:
        return None
    if (
        st.session_state.get("chat_index") is not None
        and st.session_state.get("chat_index_pdf_id") == st.session_state.pdf_id
    ):
        return st.session_state.chat_index
    selecao = st.session_state.get("selecao")
    if selecao:
        indice = biblioteca.IndiceBiblioteca(ui.perfil(), selecao.partes)
        st.session_state.chat_index = indice
        st.session_state.chat_index_pdf_id = st.session_state.pdf_id
        st.session_state.chat_index_avisos = []
        return indice
    paginas = extrair_paginas(st.session_state.pdf_bytes)
    validar_texto(paginas)
    chunks, avisos = chunk_por_paginas(paginas, max_tokens=250, sobreposicao=40)
    if not chunks:
        raise ValueError("Não encontrei texto aproveitável no PDF.")
    indice = Indice(get_model(MODELO_PADRAO), chunks)
    st.session_state.chat_index = indice
    st.session_state.chat_index_pdf_id = st.session_state.pdf_id
    st.session_state.chat_index_avisos = avisos
    return indice


def _memoria_do_pdf() -> Memoria | None:
    estado = st.session_state
    if not banco_habilitado():
        st.caption("Conversa temporária · disponível apenas nesta sessão.")
        return None

    perfil = ui.perfil()
    memoria = Memoria(perfil, estado.pdf_sha256)
    if estado.chat_banco_id != memoria:
        estado.chat_banco_id = memoria
        estado.chat_banco_erro = None
        estado.chat_anteriores = False
        try:
            estilo, mensagens = memoria.carregar(MAX_MESSAGES + 1)
            ui.carregar_resultados(memoria)
            estado.chat_estilo = estilo
            estado.chat_estilo_seletor = estilo
            estado.chat_messages = mensagens[-MAX_MESSAGES:]
            estado.chat_anteriores = len(mensagens) > MAX_MESSAGES
        except (SQLAlchemyError, ValueError):
            estado.chat_banco_erro = "Não consegui recuperar a conversa do MariaDB."

    if estado.chat_banco_erro:
        st.warning(
            estado.chat_banco_erro + " A conversa continua nesta sessão. "
            "Recarregar substitui as mensagens temporárias pelo histórico salvo."
        )
        if estado.notas_pendentes:
            st.caption("Ao reconectar, as notas pendentes desta sessão serão salvas. "
                       "Reconecte antes de sair para não perdê-las.")
        if st.button("Recarregar histórico salvo", key="chat_reconectar"):
            estado.chat_banco_id = None
            st.rerun()
        return None

    st.caption("MariaDB · Mensagens, atividades e trechos consultados ficam salvos neste perfil.")
    return memoria


def _controles_historico(memoria: Memoria | None) -> None:
    estado = st.session_state
    if memoria is None:
        if st.button("Limpar conversa nesta sessão", key="chat_limpar"):
            estado.chat_messages = limpar_memoria()
            st.rerun()
        return

    if estado.chat_anteriores and st.button("Mostrar mensagens anteriores"):
        limite = len(estado.chat_messages) + MAX_MESSAGES
        try:
            _, mensagens = memoria.carregar(limite + 1)
            estado.chat_messages = mensagens[-limite:]
            estado.chat_anteriores = len(mensagens) > limite
        except (SQLAlchemyError, ValueError):
            estado.chat_banco_erro = "Não consegui carregar as mensagens anteriores."
        st.rerun()

    with st.popover("Limpar conversa"):
        st.write("Apagar mensagens e planos desta conversa? As notas serão mantidas.")
        if st.button("Confirmar exclusão", key="chat_limpar"):
            try:
                memoria.limpar()
            except (SQLAlchemyError, ValueError):
                st.error("Não consegui confirmar a exclusão no MariaDB. Tente de novo.")
                return
            estado.chat_messages = limpar_memoria()
            estado.chat_anteriores = False
            st.rerun()


def aba_estudo():
    arquivo = ui.arquivo_estudo()
    total_paginas, erro_pdf = _preparar_pdf(arquivo)
    if erro_pdf:
        st.error(erro_pdf)
    elif arquivo:
        st.caption(f"{arquivo.name} · {total_paginas} páginas")
        if isinstance(arquivo, biblioteca.Arquivo) and len(arquivo.partes) > 1:
            for _, nome, inicio, tamanho in arquivo.partes:
                st.caption(f"Páginas {inicio+1}–{inicio+tamanho} · {nome}")
    aba_assistente()
    if not arquivo and not st.session_state.geracao and not st.session_state.questoes:
        return
    st.divider()
    with st.expander("Simulado interativo com correção", expanded=False):
        aba_simulado(arquivo, total_paginas, erro_pdf)


def aba_assistente():
    st.markdown(
        """
        <style>
        div[class*="st-key-chat_user_"] {
            width: 82%;
            margin: .7rem 0 .7rem auto;
            padding: .5rem 1rem .8rem;
            border: 1px solid color-mix(in srgb, #25d366 55%, var(--secondary-background-color));
            border-radius: 1.1rem .35rem 1.1rem 1.1rem;
            background: color-mix(in srgb, #25d366 25%, var(--secondary-background-color));
            color: var(--text-color);
        }
        div[class*="st-key-chat_assistant_"] {
            width: 88%;
            margin: .7rem auto .7rem 0;
            padding: .5rem 1rem .8rem;
            border: 1px solid color-mix(in srgb, #4b91e2 48%, var(--secondary-background-color));
            border-radius: .35rem 1.1rem 1.1rem 1.1rem;
            background: color-mix(in srgb, #4b91e2 17%, var(--secondary-background-color));
            color: var(--text-color);
        }
        .questia-chat-author {
            margin: 0 0 .35rem;
            font-size: .78rem;
            font-weight: 700;
        }
        .questia-chat-author-user {
            color: color-mix(in srgb, #087e65 78%, var(--text-color));
        }
        .questia-chat-author-assistant {
            color: color-mix(in srgb, #2563a8 78%, var(--text-color));
        }
        div[class*="st-key-chat_user_"] [data-testid="stMarkdownContainer"] p,
        div[class*="st-key-chat_assistant_"] [data-testid="stMarkdownContainer"] p {
            line-height: 1.62;
        }
        div[data-testid="stChatInput"] {
            border-radius: 1rem;
            border-color: color-mix(in srgb, var(--primary-color) 45%, var(--secondary-background-color));
            box-shadow: 0 0 0 2px color-mix(in srgb, var(--primary-color) 9%, transparent);
        }
        @media (max-width: 640px) {
            div[class*="st-key-chat_user_"],
            div[class*="st-key-chat_assistant_"] {
                width: 100%;
                margin-left: 0;
                margin-right: 0;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    com_pdf = st.session_state.pdf_bytes is not None
    if not com_pdf and st.session_state.pdf_erro:
        return
    try:
        config = carregar_configuracao()
    except Exception as erro:
        st.error(f"Não consegui carregar os padrões do assistente: {erro}")
        return

    memoria = _memoria_do_pdf()
    historico = st.session_state.get("historico_leitura")
    if historico:
        st.subheader(historico[1])
        st.caption("Você pode responder às questões salvas aqui. Para fazer novas perguntas sobre o "
                   "conteúdo, reabra o PDF em Material de estudo.")
    elif not st.session_state.chat_messages:
        st.subheader(saudacao(ui.nome()) + " O que vamos estudar?")
        prefs = ui.preferencias()
        if prefs.get("minutos"):
            st.caption(f"Seu ritmo de estudo · {prefs['minutos']} minutos por dia")
        if not com_pdf and prefs.get("disciplinas"):
            st.text("Disciplinas · " + prefs["disciplinas"])
        st.write("Posso explicar um conceito, criar exercícios ou montar um plano com você."
                 if not com_pdf else "Pergunte sobre o material ou combine pedidos de resumo, questões e plano.")
    with st.expander("Preferências do assistente", expanded=False):
        estilos = config["estilos"]
        estilo_atual = st.session_state.get("chat_estilo", "simples")
        if st.session_state.get("chat_estilo_seletor") not in estilos:
            st.session_state.chat_estilo_seletor = estilo_atual if estilo_atual in estilos else "simples"
        estilo = st.selectbox(
            "Estilo de explicação",
            options=list(estilos),
            format_func=lambda chave: estilos[chave]["nome"],
            key="chat_estilo_seletor",
        )
        st.session_state.chat_estilo = estilo
        if memoria and estilo != estilo_atual:
            try:
                memoria.salvar_estilo(estilo)
            except (SQLAlchemyError, ValueError):
                st.session_state.chat_banco_erro = "Não consegui salvar o estilo de explicação."
                st.rerun()

        provedores = provedores_para_ui()
        provedor_inicial_chat = provedor_inicial()
        if provedor_inicial_chat not in provedores and provedores:
            provedor_inicial_chat = provedores[0]
        if not provedores:
            st.error("Nenhum provedor disponível. Configure uma chave no .env.")
            return
        provedor = st.selectbox(
            "Provedor do assistente",
            provedores,
            index=provedores.index(provedor_inicial_chat),
            format_func=rotulo_provedor,
            key="chat_provedor",
        )
        st.caption(PROVEDORES[provedor].limite)
        if PROVEDORES[provedor].experimental:
            st.caption("Provedor experimental; disponibilidade e limites variam por conta.")
        if provedor == "opencode_go":
            st.caption(
                "O OpenCode Go é voltado principalmente a agentes de programação. "
                "Confirme que o uso pelo QuestIA é compatível com os termos da sua conta."
            )
        if provedor == "ollama" and not ollama_disponivel():
            st.caption("Ollama não detectado. Instale-o ou escolha outro provedor.")

        modo_ollama = provedor == "ollama" or (
            provedor == "nvidia" and usa_ollama_local("nvidia") and ollama_disponivel()
        )
        catalogo_ativo = bool(
            st.session_state.catalogo_provedor == provedor
            and st.session_state.catalogo
            and not modo_ollama
        )
        opcoes = (
            st.session_state.catalogo
            if catalogo_ativo
            else modelos_do_provedor(provedor)
        )
        try:
            modelo_padrao = get_modelo(provedor)
        except Exception as erro:
            modelo_padrao = opcoes[0] if opcoes else ""
            st.warning(str(erro))
        if modelo_padrao and modelo_padrao not in opcoes:
            opcoes = [modelo_padrao, *opcoes]
        if catalogo_ativo:
            st.caption("Catálogo completo da API; alguns modelos podem não estar liberados.")
        col_modelo, col_catalogo = st.columns([3, 1])
        modelo = col_modelo.selectbox(
            "Modelo do assistente",
            opcoes,
            index=opcoes.index(modelo_padrao) if modelo_padrao in opcoes else 0,
            format_func=lambda nome: rotulo_modelo(provedor, nome),
            key="chat_modelo",
        )
        reservas = [m for m in ids_modelos(provedor) if m != modelo and (
            (provedor == "nvidia" and not modo_ollama)
            or (provedor == "openrouter" and m.endswith(":free")))]
        reserva = None
        if reservas:
            reserva = st.selectbox(
                "Modelo reserva no mesmo provedor", [None, *reservas],
                index=1 if provedor == "nvidia" else 0,
                format_func=lambda m: rotulo_modelo(provedor, m) if m else "Desativado",
                help="Se o modelo ficar indisponível, o mesmo provedor recebe uma segunda tentativa.",
                key=f"reserva_{provedor}_{modelo}",
            )
        st.session_state.reserva = reserva
        rotulo_catalogo = (
            "Usar modelos conhecidos" if catalogo_ativo else "Carregar catálogo completo"
        )
        if col_catalogo.button(rotulo_catalogo, key="chat_catalogo_toggle"):
            if catalogo_ativo:
                st.session_state.catalogo = None
                st.session_state.catalogo_provedor = None
                st.rerun()
            try:
                with st.spinner("Consultando modelos..."):
                    st.session_state.catalogo = listar_modelos_texto(provedor)
                    st.session_state.catalogo_provedor = provedor
                st.rerun()
            except Exception as erro:
                st.warning(f"Não consegui carregar o catálogo: {erro}")
        try:
            get_client(provedor)
            if st.button("Testar modelos selecionados", help="Envia apenas um pedido curto de teste, sem histórico nem arquivos."):
                for alvo in filter(None, (modelo, reserva)):
                    with st.spinner(f"Testando {alvo}..."):
                        ok, detalhe = testar_modelo(provedor, alvo)
                    (st.success if ok else st.warning)(f"{alvo} · {detalhe}")
        except Exception as erro:
            st.warning(str(erro))

    st.caption(
        f"Provedor ativo nesta conversa: {PROVEDORES[provedor].nome} · "
        f"modelo {rotulo_modelo(provedor, modelo)}"
        + (f" · reserva {rotulo_modelo(provedor, reserva)}" if reserva else "")
    )

    _controles_historico(memoria)

    pedido_sugerido = None
    if not st.session_state.chat_messages and com_pdf:
        col_a, col_b, col_c = st.columns(3)
        if col_a.button("Do que trata o PDF?", key="sugestao_visao_geral", width="stretch"):
            pedido_sugerido = "Do que se trata este arquivo?"
        if col_b.button("Resumo e flashcards", key="sugestao_revisao", width="stretch"):
            pedido_sugerido = "Resuma o arquivo e crie 3 flashcards sobre os principais conceitos."
        if col_c.button("Crie questões", key="sugestao_questoes", width="stretch"):
            pedido_sugerido = "Crie 3 questões sobre os assuntos principais do PDF."

    elif not historico and not st.session_state.chat_messages:
        for col, sugestao in zip(st.columns(3), ("Olá, tudo bem?", "Por onde começar?", "O que você pode fazer?")):
            if col.button(sugestao, width="stretch"):
                pedido_sugerido = sugestao

    for indice_mensagem, mensagem in enumerate(st.session_state.chat_messages):
        eh_usuario = mensagem["role"] == "user"
        papel = "user" if eh_usuario else "assistant"
        autor = "Você" if eh_usuario else "Questly · assistente"
        autor_classe = "user" if eh_usuario else "assistant"
        with st.container(key=f"chat_{papel}_{indice_mensagem}"):
            st.markdown(
                f"<div class='questia-chat-author questia-chat-author-{autor_classe}'>"
                f"{'🎓' if eh_usuario else '📘'} &nbsp; {autor}</div>",
                unsafe_allow_html=True,
            )
            if mensagem.get("erro"):
                st.error(mensagem["content"])
            elif not eh_usuario and mensagem.get("recursos", {}).get("quizzes"):
                ui.quiz_no_chat(mensagem, memoria)
            elif mensagem.get("acao") == "flashcards" and mensagem.get("recursos", {}).get("cartoes"):
                st.markdown("Tente responder antes de abrir cada cartão.")
            else:
                st.markdown(mensagem["content"])
            if not eh_usuario:
                ui.acoes_da_mensagem(mensagem, memoria)
            acao = mensagem.get("acao")
            if acao in config["acoes"]:
                st.caption(f"Ação · {config['acoes'][acao]['nome']}")
            if mensagem.get("fontes"):
                with st.expander("Fontes consultadas"):
                    for fonte in mensagem["fontes"]:
                        score = (
                            f" · score {fonte['score']:.3f}"
                            if fonte.get("score") is not None
                            else ""
                        )
                        etapas = fonte.get("etapas", [])
                        uso = " · Etapas " + ", ".join(map(str, etapas)) if etapas else ""
                        st.markdown(f"**{fonte['pagina']}**{score}{uso}")
                        st.caption(fonte["texto"][:700])

    if historico:
        return

    historico_anterior = st.session_state.chat_messages
    if (
        len(historico_anterior) >= 2
        and historico_anterior[-1].get("erro")
        and historico_anterior[-2]["role"] == "user"
        and st.button(
            f"Tentar novamente com {rotulo_modelo(provedor, modelo)}",
            key="chat_repetir",
        )
    ):
        pedido_sugerido = historico_anterior[-2]["content"]
        # Substitui a tentativa que falhou sem reenviar a pergunta duas vezes.
        historico_anterior = historico_anterior[:-2]

    sugestoes = []
    ultimo = historico_anterior[-1].get("recursos", {}) if historico_anterior else {}
    if ultimo.get("aguardando_tema"):
        if com_pdf:
            sugestoes.append("Usar o PDF inteiro")
        sugestoes.append("Cancelar")
    elif ultimo.get("quizzes") and not any(
        r["id"] == ultimo["quizzes"][0]["id"] for r in ui.do_material()
    ):
        sugestoes.append("Mostre o gabarito")
    if ui.do_material() and not ultimo.get('aguardando_tema'):
        sugestoes.extend(["Revisar erros", "Adapte meu plano", "Meu desempenho"])
    if sugestoes:
        for col, texto in zip(st.columns(len(sugestoes)), sugestoes):
            if col.button(texto, width="stretch"):
                pedido_sugerido = texto
    convite = ("Digite o assunto que quer estudar…" if ultimo.get("aguardando_tema")
               else "Escreva uma mensagem…")
    pedido = st.chat_input(convite) or pedido_sugerido
    if pedido:
        st.session_state.chat_messages = adicionar_mensagem(
            historico_anterior, "user", pedido
        )
        andamento = st.empty()

        def mostrar_etapa(numero, total, nome):
            andamento.progress((numero - 1) / total, text=f"Etapa {numero} de {total} · {nome}")

        recursos = {}
        try:
            arquivo_nome = st.session_state.pdf_assinatura[0][:255] if com_pdf else "Conversa geral"
            with (
                st.spinner("Preparando resposta..."),
                sessao_opencode(st.session_state.chat_session_id),
                monitorar(recursos, reserva),
            ):
                indice = _indice_do_pdf if com_pdf else None
                acao, resposta, fontes = processar_mensagem(
                    pedido,
                    historico_anterior,
                    indice,
                    estilo,
                    modelo,
                    provedor,
                    progresso=mostrar_etapa,
                    recursos=recursos, resultados=ui.do_material(),
                    nome=ui.nome(), arquivo=arquivo_nome, preferencias=ui.preferencias(),
                )
            if "resultado" in recursos:
                original = recursos["resultado"]
                salvo = ui.registrar(original, memoria)
                if salvo["respostas"] != original["respostas"]:
                    resposta = "A primeira tentativa já estava registrada.\n\n" + gabarito(salvo)
                    recursos["resultado"] = salvo
            st.session_state.chat_messages = adicionar_mensagem(
                st.session_state.chat_messages,
                "assistant",
                resposta,
            )
            st.session_state.chat_messages[-1].update({"acao": acao, "fontes": fontes})
            if recursos:
                st.session_state.chat_messages[-1]["recursos"] = recursos

            if memoria:
                try:
                    memoria.salvar_turno(
                        arquivo_nome, pedido, resposta, acao, fontes, recursos or None
                    )
                    if len(historico_anterior) + 2 > MAX_MESSAGES:
                        st.session_state.chat_anteriores = True
                except (SQLAlchemyError, ValueError):
                    st.session_state.chat_banco_erro = "Não consegui confirmar a gravação no MariaDB."
        except Exception as erro:
            if isinstance(erro, APIStatusError):
                detalhe = {
                    400: "O provedor recusou o pedido. Tente uma mensagem menor ou outro modelo.",
                    401: "Confira a chave de acesso do provedor.",
                    403: "A conta não tem acesso a esse recurso.",
                    404: "Escolha outro modelo disponível para sua conta.",
                    429: "Limite de uso atingido. Aguarde antes de tentar de novo.",
                }.get(erro.status_code, "Falha no serviço de IA. Tente novamente mais tarde.")
                detalhe = f"{detalhe} (HTTP {erro.status_code})"
            elif isinstance(erro, SQLAlchemyError):
                detalhe = "Não consegui consultar a biblioteca. Confira a conexão com o banco."
            else:
                detalhe = str(erro)
            st.session_state.chat_messages = adicionar_mensagem(
                st.session_state.chat_messages,
                "assistant",
                f"Não consegui concluir esse pedido. {detalhe}",
            )
            st.session_state.chat_messages[-1]["erro"] = True
            st.session_state.chat_messages[-1]["recursos"] = {
                k: recursos[k] for k in ("chamadas", "etapas", "alternativo") if k in recursos
            }
        st.rerun()


init_state()
acesso.exigir_login()
ui.lateral()
st.title("Questly")
aba1, painel, aba2, aba3 = st.tabs(["Estudar", "Progresso", "Como funcionou", "Fundamentos"])
with aba1:
    aba_estudo()
with painel:
    ui.progresso()
with aba2:
    aba_como_funcionou()
with aba3:
    aba_fundamentos()
