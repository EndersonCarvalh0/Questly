# QuestIA

Na aba **Estudar**, envie um PDF e converse com o material: peça explicações, questões, resumos, flashcards ou planos de estudo. A mesma página também mantém um simulado interativo com correção. Com o MariaDB configurado, reenvie o mesmo PDF para retomar a conversa em outra sessão.

Gerador e avaliador de questões de múltipla escolha a partir de um PDF de aula. O app extrai o texto, recupera os trechos mais relevantes com RAG e usa um LLM para criar um simulado com gabarito, justificativa, evidência e página de origem.

O foco é a rastreabilidade: cada questão deve estar sustentada por um trecho real do material e indicar a página correta. A documentação completa está em `docs/PROJETO.md`.

## Fluxograma do Questly

[Apresentação em PDF](docs/fluxograma/Questly.pdf) · [Arquivo editável no draw.io](docs/fluxograma/Questly.drawio) · [Detalhes da geração e validação de questões](docs/fluxograma/02-validacao-de-questoes.png)

![Fluxo do Questly desde o acesso até a revisão, com os caminhos do chat e do simulado](docs/fluxograma/01-fluxo-de-estudo.png)

## O que o app faz

1. Recebe um PDF com texto selecionável.
2. Extrai o texto página a página.
3. Reúne o chat e o simulado interativo na página **Estudar**; o simulado pode filtrar um intervalo de páginas.
4. Divide o material em chunks que respeitam o limite de tokens do modelo de embeddings.
5. Gera embeddings locais e recupera os trechos mais relevantes ao pedido feito no chat (ou os mais centrais para o PDF inteiro).
6. Monta um prompt com os trechos recuperados e pede uma questão por vez ao LLM.
7. Valida a resposta de forma determinística: JSON, alternativas, evidência no contexto e página real do trecho.
8. Permite pedir atividades em linguagem natural no chat e também responder um simulado interativo, com nota e exportação em JSON ou Markdown.
9. Permite interromper a geração após a questão atual e mostra o tempo do pipeline na aba **Como funcionou**.
10. Mostra na aba **Como funcionou** os testes executados em cada tentativa, com título e status detalhado.
11. Permite combinar atividades em uma mensagem. O assistente seleciona ações de `config/funcoes.json` e usa os estilos de `config/estilos_explicacao.json`.

### Detalhes da geração

- **Pedidos pelo chat:** informe o tema e a atividade na mesma mensagem, por exemplo: “Explique fotossíntese e crie três questões sobre o tema”.
- **Retry por questão:** até 3 tentativas; cada nova tentativa recebe o motivo da rejeição anterior.
- **Descarte:** questões que continuam inválidas são descartadas e o app informa quantas foram.
- **Embaralhamento:** as alternativas são embaralhadas após a validação, com distribuição equilibrada da posição da correta, para reduzir o viés de posição do modelo.
- **Correção de página:** a página informada pelo modelo é substituída pela página real do chunk que contém a evidência.
- **Interface sem travar:** o pipeline roda em thread separada, com barra de progresso e etapa atual.

### Sobre o termo "avaliador"

Neste projeto, "avaliador" significa validação determinística das questões geradas (formato, estrutura, evidência no contexto e página real). Não há juiz LLM atribuindo nota de qualidade pedagógica. Isso mantém o resultado previsível, barato e fácil de explicar.

## Fluxo do pipeline

```text
PDF
  -> extração de texto página a página
  -> limpeza e validação do texto
  -> chunking com limite de tokens
  -> filtro opcional por páginas
  -> embeddings locais
  -> índice vetorial em memória
  -> recuperação top-k
  -> montagem do contexto
  -> prompt
  -> LLM
  -> extração do JSON
  -> validação Pydantic
  -> validação de evidência
  -> correção da página
  -> simulado
```

O modelo de embeddings e o índice vetorial rodam localmente. O provedor de IA selecionado recebe os trechos recuperados e, no chat, o contexto recente. A geração do simulado pede uma questão por chamada para permitir novas tentativas e cancelamento.

## Os 5 conteúdos da unidade

| Conteúdo | Como aparece no projeto |
| --- | --- |
| Tokenização | `src/chunking.py`: tokenizer do `e5-small`; chunks de até 250 tokens com sobreposição de 40 (o modelo aceita até 512), contagem com prefixo e tokens especiais |
| Embeddings | `src/embeddings.py`: `intfloat/multilingual-e5-small`, prefixos `passage:` e `query:`, normalização e cosseno |
| Transformer | `src/llm.py`: o LLM é um Transformer; o encoder gera embeddings e o decoder gera a resposta |
| Engenharia de prompt | `src/prompts.py`: prompt v1 simples e v2 com regras, exemplo, evidência literal e página |
| RAG | `src/retrieval.py` e `src/pipeline.py`: extração, chunking, indexação, top-k, prompt e validação |

A aba **Fundamentos** do app explica cada conteúdo, mostra estatísticas da última execução e tem uma ferramenta para contar tokens de um texto de exemplo.

## Requisitos

- Python 3.11 ou superior (testado com Python 3.13).
- Chave gratuita da NVIDIA NIM: https://build.nvidia.com/settings/api-keys.
- Nenhum cartão de crédito e nenhum serviço pago são necessários.

## Instalação

No Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Em Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

O `requirements.txt` fixa `torch==2.14.1`; no desenvolvimento usamos a wheel de CPU. Se a instalação precisar de uma wheel específica, instale o PyTorch pelo índice oficial antes de rodar o `pip install -r requirements.txt`.

### Principais tecnologias

| Tecnologia | Versão | Uso |
| --- | ---: | --- |
| Streamlit | 1.66.0 | Interface web |
| PyMuPDF | 2.0 | Extração de texto e contagem de páginas |
| sentence-transformers | 6.1.0 | Embeddings locais |
| PyTorch | 2.14.1 | Backend dos embeddings |
| NumPy | 2.4.6 | Vetores e similaridade |
| Pydantic | 2.14.1 | Validação do schema da questão |
| OpenAI Python SDK | 3.35.1 | Cliente compatível com as APIs dos provedores |
| python-dotenv | 1.2.4 | Leitura do `.env` |

## Configuração

Copie `.env.example` para `.env` e preencha a chave da NVIDIA:

```ini
LLM_BASE_URL=https://integrate.api.nvidia.com/v1
LLM_API_KEY=nvapi-...
LLM_PROVIDER=nvidia
LLM_MODEL=nvidia/nemotron-3.5-bolt-e4b
```

O `.env` está no `.gitignore` e nunca deve ser commitado. As chaves ficam apenas em variáveis de ambiente ou no `.env` local, e nenhuma chave é exibida na interface.

Variáveis opcionais:

| Variável | Uso |
| --- | --- |
| `LLM_PROVIDER` | Provedor inicial: `nvidia`, `ollama`, `openrouter`, `groq` ou `gemini` |
| `LLM_THINKING` | Ativa raciocínio estendido do Nemotron quando suportado |
| `LLM_MAX_TOKENS` | Limite de tokens da resposta |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | Endereço e modelo do Ollama local |
| `OPENROUTER_API_KEY` / `OPENROUTER_MODEL` | Configuração do OpenRouter |
| `GROQ_API_KEY` / `GROQ_MODEL` | Configuração do Groq |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | Configuração do Gemini |

Para usar o OpenCode Go, preencha `OPENCODE_API_KEY` no `.env` com uma chave da OpenCode Console, escolha **OpenCode Go** em **Preferências do assistente** e clique em **Carregar catálogo completo** para selecionar um modelo habilitado na sua conta. A aplicação envia o cabeçalho de sessão exigido pelo Go. O serviço é voltado principalmente a agentes de programação; confira se o uso pelo QuestIA se enquadra nos termos da conta. Os modelos compartilham os limites de uso Go.
## Memória com MariaDB 11.8

Para configurar o banco local pela primeira vez, instale as dependências do projeto, abra o Docker Desktop e execute na raiz do repositório.

```powershell
.\.venv\Scripts\python.exe dev\configurar_banco.py
docker compose --env-file .env.mariadb up -d --wait db
.\.venv\Scripts\python.exe -m alembic upgrade head
```

O primeiro comando gera senhas aleatórias em `.env.mariadb` e preserva o arquivo se já existir. Guarde esse arquivo junto com as credenciais locais e fora do Git. O Docker publica o banco `questly` em `127.0.0.1:3307` e conserva os dados em um volume. O aplicativo usa a conta `questly_app`. As migrações do Alembic criam as tabelas e devem ser reaplicadas quando o projeto receber novas versões do esquema.

Para iniciar novamente o banco, use o mesmo comando `docker compose` acima. Para parar sem apagar os dados, use `docker compose --env-file .env.mariadb stop db`. Mudar senhas no arquivo depois de inicializar o volume exige mudar também as senhas correspondentes no servidor.

### Como a memória funciona

- O perfil vem de `QUESTLY_PERFIL` no `.env` e o padrão é `local`. O perfil identifica a instalação e não exige senha. Quem acessar o mesmo aplicativo compartilhará esse perfil. Mantenha o Streamlit restrito ao computador local.
- O histórico pertence ao perfil e ao conteúdo do PDF (SHA-256). Renomear o arquivo mantém a conversa. Um PDF com outro conteúdo inicia uma conversa separada.
- O banco guarda o nome e o identificador do arquivo, as mensagens, as ações, os trechos consultados e o estilo de explicação. O PDF original e o índice vetorial ficam na sessão. Remover o PDF da tela preserva o histórico.
- Ao reabrir o material, o chat mostra as últimas 20 mensagens e permite carregar as anteriores. O agente recebe até seis mensagens recentes. Para apagar as mensagens desse perfil e PDF, abra **Limpar conversa** e confirme a exclusão.
- `QUESTLY_DB_ENABLED=auto` ativa a persistência quando existe `.env.mariadb` ou a variável de ambiente `MARIADB_DATABASE`. Use `false` para manter apenas a sessão. Quando o banco falha, o chat exibe um aviso e continua em memória. Recarregar o histórico substitui o conteúdo temporário pelo salvo.

Para um servidor MariaDB existente, crie um banco dedicado com codificação `utf8mb4`, configure `MARIADB_HOST`, `MARIADB_PORT`, `MARIADB_DATABASE`, `MARIADB_USER` e `MARIADB_PASSWORD` em `.env.mariadb` ou no ambiente do processo e execute o comando do Alembic. O usuário de migração precisa de permissão para criar e alterar as tabelas do projeto.

## Provedores

- **NVIDIA NIM:** provedor principal recomendado para a demo. Modelo padrão: `nvidia/nemotron-3.5-bolt-e4b`, escolhido pela equipe por qualidade e velocidade nas tarefas do QuestIA. O app mantém outros modelos e provedores selecionáveis para comparação. A disponibilidade varia por conta; o app tem um botão para carregar o catálogo completo da API ou voltar aos modelos conhecidos.
- **Ollama local:** opcional. O app esconde a opção quando o servidor não responde em `http://localhost:11434` (exceto se `LLM_PROVIDER=ollama` estiver fixado, para mostrar o erro). A demo não depende dele. Modelos catalogados: `qwen2.5:3b`, `qwen2.5:7b` e `llama3.2:3b`.
- **OpenRouter, Groq e Gemini:** experimentais. Ficam separados e rotulados na interface. Não são o caminho principal da apresentação e não há fallback automático para modelos pagos.

| Provedor experimental | Limite gratuito |
| --- | --- |
| OpenRouter (modelos `:free`) | 20 req/min e 50 req/dia |
| Groq | 30 req/min e 1.000 req/dia |
| Google Gemini | Limites por modelo no free tier |

Tratamento de erros: 401, 403 e 404 são fatais e explicados ao usuário. Se um provedor retornar 429, a geração para e mostra o erro com orientação para aguardar ou trocar de provedor ou modelo. Não há fallback para plano pago.

## Executar

Na página **Estudar**, envie um PDF e use o chat para consultar o material, pedir explicações, gerar questões, resumos, flashcards ou planos de estudo. Abra **Simulado interativo com correção** na mesma página para responder um teste e ver sua nota.

Pedidos amplos como “do que se trata este arquivo?” geram uma visão geral baseada em trechos distribuídos pelo PDF, com referências às páginas.

### Como combinar atividades

Experimente pedir “Resuma o arquivo, crie três flashcards sobre testes de software e organize uma revisão de dois dias com 15 minutos por dia”.

O modelo recebe o catálogo de funções e até seis mensagens anteriores. Ele pode propor uma sequência como esta.

```json
{
  "acoes": [
    {"acao": "resumo"},
    {"acao": "flashcards", "consulta": "testes de software", "quantidade": 3},
    {"acao": "plano_estudo", "objetivo": "Revisar testes de software", "dias": 2, "minutos_por_dia": 15}
  ]
}
```

O Python valida a lista inteira antes de começar. Cada pedido pode ter de uma a seis ações. O assistente segue a ordem planejada, mostra o progresso e indica quais etapas consultaram cada trecho. Se uma atividade falhar na validação, as demais podem continuar. Uma falha de conexão ou do provedor interrompe a sequência e preserva as respostas já concluídas.

Para planos de estudo, o padrão é sete dias com até 30 minutos por dia. O aplicativo verifica os dias e soma as durações das atividades de cada dia. Se o plano gerado for inválido, o modelo recebe o motivo e tem uma nova tentativa.

### Como iniciar o aplicativo

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

ou, com o ambiente ativado:

```bash
streamlit run app.py --server.address 127.0.0.1
```

Acesse `http://localhost:8501`. Depois, envie um PDF de aula, escolha o provedor e o modelo, defina de 1 a 5 questões e clique em **Gerar questões**. O resultado pode ser corrigido e exportado em JSON ou Markdown.

Durante a geração, o app mostra o progresso e o botão **Parar geração**. A parada é cooperativa: a questão atual termina, as questões já concluídas são mantidas e a próxima não começa. O botão não aborta a chamada HTTP em andamento; o app espera a resposta atual (timeout de 120 s). O tempo total do pipeline aparece em **Como funcionou**; se a geração for interrompida, aparece como **Tempo até a interrupção**.

Na mesma aba, cada tentativa mostra os testes com título e status. O detalhe aparece apenas quando um teste falha ou corrige a página; os logs completos ficam no expander **Logs técnicos**.

## Validação das questões

| Checagem | O que verifica |
| --- | --- |
| Chamada ao LLM | Se a API respondeu sem erro |
| Formato JSON | Se a resposta contém um objeto JSON válido |
| Estrutura, alternativas e índice | Campos obrigatórios, quatro alternativas distintas e índice da correta entre 0 e 3 |
| Evidência no contexto | Se a evidência aparece literalmente no contexto recuperado, após normalização (espaços, hifenização, acentos e pontuação) |
| Página da evidência | Se a página real do trecho confere; corrige quando necessário |

Status possíveis: `ok`, `falhou`, `corrigida` e `nao_executado`.

O schema Pydantic da questão exige `enunciado` e `justificativa` com pelo menos 10 caracteres, exatamente 4 alternativas não vazias e distintas, `correta` entre 0 e 3, `evidencia` com pelo menos 5 caracteres e `pagina` maior ou igual a 1.

## Testes e benchmark

Testes locais (não usam API):

```powershell
.\.venv\Scripts\python.exe dev\test_chunking.py
.\.venv\Scripts\python.exe dev\test_retrieval.py
.\.venv\Scripts\python.exe dev\test_validate.py
.\.venv\Scripts\python.exe dev\test_filtro_paginas.py
.\.venv\Scripts\python.exe dev\test_geracao.py
.\.venv\Scripts\python.exe dev\test_cancelamento.py
.\.venv\Scripts\python.exe dev\test_app.py
.\.venv\Scripts\python.exe dev\test_agent.py
.\.venv\Scripts\python.exe dev\test_performance.py
```

Para testar a memória com MariaDB ativo, execute os comandos abaixo. O teste usa perfis temporários exclusivos, remove esses perfis ao terminar e simula a IA.

```powershell
.\.venv\Scripts\python.exe -m alembic check
.\.venv\Scripts\python.exe dev\test_mariadb.py
```

Testes de integração com provedores:

```powershell
.\.venv\Scripts\python.exe dev\test_providers.py --provedor nvidia
```

Também existem `dev/test_llm.py` (verifica se a NVIDIA devolve JSON válido de `Questao`) e `dev/test_modelos.py` (descobre quais modelos a conta realmente pode invocar).

Benchmark do gerador com o mesmo pipeline do app:

```powershell
.\.venv\Scripts\python.exe eval\benchmark.py --n 3
```

O benchmark compara os prompts v1 e v2, mede o tempo e grava o relatório em `eval/resultados.md`. Ele usa NVIDIA por padrão e não faz fallback pago.

### Resultados da execução de validação

Com o PDF `Aula01_ConceitosBasicos.pdf`, 3 questões por versão e o modelo `nvidia/nemotron-3-ultra-550b-a55b`:

| Versão | Válidas | Descartadas | Duplicadas | Página corrigida | Tempo |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1 | 3 | 0 | 2 | 0 | 27,9 s |
| v2 | 3 | 0 | 0 | 0 | 17,8 s |

As duas versões passaram na validação, mas o v1 repetiu o mesmo enunciado em duas questões. O v2 usa a lista de temas já criados e gerou três questões distintas, além de recuperar melhor a justificativa quando o modelo a omitia.

## Estrutura

```text
app.py                 interface Streamlit
requirements.txt       dependências fixadas
.env.example           modelo de configuração, sem chaves reais
src/pipeline.py        fluxo completo do simulado
src/ingest.py          extração de texto e contagem de páginas
src/chunking.py        tokenização e chunks
src/embeddings.py      embeddings e similaridade
src/retrieval.py       índice e top-k
src/prompts.py         prompts v1 e v2
src/agent.py           roteamento das ações do assistente
src/memory.py          histórico do chat e preferências por perfil
src/database.py        conexão e modelos SQLAlchemy
compose.yaml           serviço MariaDB local
migrations/            versões do esquema do banco (Alembic)
src/schemas_agent.py   validação da intenção e do plano de estudo
config/estilos_explicacao.json estilos de explicação
config/funcoes.json    catálogo de ações e parâmetros aceitos
src/llm.py             clientes e chamadas aos provedores
src/geracao.py         geração, retry e validação
src/validate.py        checagens determinísticas
src/schema.py          modelo Pydantic da questão
src/providers.py       catálogo de provedores e modelos
dev/                   testes manuais e de integração
eval/                  PDF de exemplo, benchmark e resultados
docs/                  documentação completa e roteiro da apresentação
```

## Limitações

- Os perfis são locais e não há autenticação individual.
- O assistente não envia e-mails; os planos e atividades podem ser copiados da interface.

- PDFs digitalizados (imagem) não funcionam; é preciso texto selecionável.
- A parada é cooperativa: não interrompe a chamada HTTP em andamento.
- Modelos gratuitos podem ter latência variável e limites de uso.
- A qualidade das questões depende do material e do modelo escolhido.
- O app não edita questões na interface; a saída é exportável em JSON e Markdown.
- O histórico de notas dos simulados e o índice de embeddings ainda não são persistidos.
- A demonstração roda localmente. O Docker é opcional para o banco de dados.
- O projeto não usa juiz LLM para avaliar as questões; as checagens são determinísticas e focadas em formato, evidência e página.

## Escopo acadêmico

O projeto foi pensado para execução local (máquina da equipe), com interface web em Streamlit. Notebooks, quando existirem, servem apenas para experimentos; a apresentação não depende do Colab. O tema é "Gerador e avaliador de questões a partir de material de aula" e deve ser alinhado previamente com o professor.
