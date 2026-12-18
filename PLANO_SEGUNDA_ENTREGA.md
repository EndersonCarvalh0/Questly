# Plano de execução — segunda entrega do QuestIA

## 1. Objetivo

Evoluir o QuestIA de um gerador de simulados para um assistente de estudos que conversa sobre materiais enviados pelo usuário, responde com base nos PDFs e pode executar algumas ações de aprendizagem.

A entrega deve demonstrar uma experiência mais aberta, parecida com um assistente de consulta ao material, mantendo o foco do projeto em rastreabilidade: quando a resposta vier do PDF, mostrar as páginas ou os trechos usados.

## 1.1. Andamento da implementação

- [x] Definir ações e estilos de explicação em JSON.
- [x] Criar schemas validados para intenção e plano de estudo.
- [x] Adicionar chat com memória de sessão e persistência opcional no MariaDB.
- [x] Recuperar conversas por perfil e conteúdo do PDF, com fontes e estilo de explicação.
- [x] Conectar perguntas, questões, resumo, flashcards e plano ao PDF por RAG.
- [x] Mostrar trechos e páginas consultados no chat.
- [x] Gerar visão geral do documento com trechos distribuídos pelo PDF.
- [x] Atualizar a interface e o README.
- [ ] Executar validação integrada com o provedor e ajustar os prompts conforme a demonstração.

O plano de estudo passa por validação Pydantic. As ações disponíveis são restritas a funções do aplicativo; não há execução de código arbitrário gerado pelo modelo.

Para a demonstração, o modelo padrão foi definido como `nvidia/nemotron-3.5-bolt-e4b`, após a equipe relatar melhor equilíbrio entre qualidade e velocidade. Os demais provedores continuam disponíveis para comparação manual.

## 2. Estado atual do projeto

O projeto já:

- recebe um PDF com texto selecionável;
- extrai o texto por página, divide-o em chunks e recupera trechos com RAG;
- gera questões de múltipla escolha com gabarito, justificativa e evidência;
- valida o formato da resposta e se a evidência aparece no material;
- oferece uma interface em Streamlit organizada em fluxos de geração de simulado;
- recupera o histórico do chat pelo conteúdo do PDF quando o MariaDB está configurado.

Essas partes devem ser reaproveitadas. A principal mudança da segunda entrega é adicionar uma conversa de linguagem natural e encaminhar os pedidos para ações bem definidas.

## 3. Escopo recomendado para esta entrega

### Funcionalidades principais

1. **Chat sobre o material**
   - Adicionar uma área de conversa com campo de texto livre.
   - Permitir perguntas e instruções sem exigir que o usuário escolha um fluxo fixo antes de escrever.
   - Recuperar trechos relevantes do PDF e usá-los como contexto para responder.
   - Exibir fontes usadas, com página e trecho quando possível.
   - Se o material não responder à pergunta, informar isso claramente.

2. **Roteamento para ações**
   - Identificar se o pedido é uma pergunta, pedido de questões, pedido de resumo ou pedido de plano de estudo.
   - Encaminhar a intenção para funções Python específicas.
   - Validar os dados recebidos antes de executar a função.
   - Informar ao usuário qual ação foi identificada, por exemplo: “Entendi que você quer um plano de estudo”.

3. **Geração de atividades**
   - Reaproveitar a geração de questões já existente.
   - Adicionar pelo menos uma atividade complementar, recomendada: flashcards ou resumo por tópicos.
   - Basear as atividades nos trechos recuperados do material.

4. **Plano de estudo simples**
   - Perguntar ou aceitar no pedido o objetivo, o prazo e o tempo disponível por dia.
   - Gerar etapas de estudo a partir dos temas identificados no material.
   - Incluir duração estimada e uma atividade por etapa.
   - Retornar o plano em estrutura validada e apresentá-lo de forma legível.

5. **Memória da conversa**
   - Guardar as mensagens recentes em `st.session_state`.
   - Manter o material ativo, estilo de explicação escolhido e atividades geradas durante a sessão.
   - Permitir limpar ou reiniciar a conversa.
   - Mostrar quando a conversa fica apenas na sessão e quando o MariaDB registra as mensagens.

6. **Padrões de explicação configuráveis em JSON**
   - Criar um arquivo de configuração com estilos como `simples`, `passo_a_passo` e `analogia`.
   - Criar também uma lista de ações disponíveis, com nome e descrição.
   - Carregar o JSON no início do uso e validar campos obrigatórios.
   - Permitir escolher um estilo na interface ou reconhecê-lo no pedido do usuário.

## 4. Itens para planos futuros

Os itens abaixo são possíveis, mas ficam fora do escopo recomendado para esta entrega:

- **Progresso pedagógico:** registrar as notas e respostas dos simulados no MariaDB para acompanhar a evolução do aluno.
- **Envio de e-mail:** integrar um serviço de e-mail, configurar credenciais e pedir confirmação do usuário antes do envio. Como etapa intermediária, permitir copiar ou baixar o plano e o resumo.
- **Mais tipos de atividades:** exercícios discursivos, mapas conceituais, revisão espaçada, cartões com repetição, desafios e atividades adaptadas ao desempenho.
- **Identificação de fluxo mais avançada:** permitir que o modelo escolha entre mais ferramentas, com registro da decisão e validação rigorosa dos argumentos.
- **Personalização contínua:** adaptar o plano com base em resultados de simulados e dificuldades observadas ao longo de várias sessões.
- **Gestão de múltiplos materiais:** manter uma biblioteca de PDFs e permitir consultas combinadas entre documentos.
- **Autenticação e perfis:** separar dados e histórico de diferentes usuários.
- **Publicação do sistema:** hospedar o app e configurar armazenamento seguro para documentos e dados.

## 5. Arquitetura sugerida

```text
mensagem do usuário
        ↓
histórico da sessão + material ativo
        ↓
identificação da intenção
        ├── pergunta → RAG → resposta com fontes
        ├── questões → gerador atual → questões validadas
        ├── resumo/flashcards → RAG → atividade estruturada
        └── plano de estudo → temas + objetivo/prazo/tempo → plano validado
```

O modelo pode ajudar a classificar a intenção e produzir conteúdo. A execução das ações deve continuar sob controle do código: usar uma lista limitada de funções, validar os parâmetros e não executar código arbitrário produzido pelo modelo.

## 6. Organização sugerida dos arquivos

Adaptar os nomes à organização final do repositório, mas manter responsabilidades separadas:

```text
app.py                         interface Streamlit e estado da sessão
src/agent.py                   roteamento e execução das ações do assistente
src/memory.py                  histórico por perfil e PDF
src/database.py                conexão e tabelas do MariaDB
migrations/                    migrações do banco com Alembic
src/schemas_agent.py           schemas Pydantic para intenção e plano
src/prompts.py                 prompts existentes e instruções do assistente
config/estilos_explicacao.json estilos de resposta
config/funcoes.json            catálogo de ações
```

O pipeline atual de geração de questões e os módulos de ingestão, chunking, recuperação e validação devem ser reutilizados sempre que possível.

## 7. Plano de execução por etapas

### Etapa 1 — Definir contratos e formatos — concluída

- Definir as intenções suportadas: `pergunta`, `questoes`, `resumo` e `plano_estudo`.
- Criar schemas validados para a intenção e para o plano de estudo.
- Definir o formato de fontes que será exibido ao usuário.
- Criar o JSON inicial de estilos de explicação e ações.

**Concluída quando:** cada intenção e saída tiver campos documentados e validação definida.

### Etapa 2 — Criar o chat e a memória da conversa — concluída

- Adicionar a interface de chat no Streamlit.
- Guardar mensagens em `st.session_state`.
- Associar o histórico ao PDF atualmente carregado.
- Adicionar controle para limpar a conversa.

**Concluída quando:** o usuário puder enviar várias mensagens e a conversa manter contexto durante a sessão.

### Etapa 3 — Implementar perguntas com RAG e fontes — concluída

- Reaproveitar a extração, chunking, embeddings e índice existentes.
- Recuperar trechos para cada pergunta do usuário.
- Montar um prompt de resposta que use os trechos fornecidos.
- Exibir páginas ou evidências usadas.
- Tratar perguntas sem suporte suficiente no PDF.

**Concluída quando:** uma pergunta sobre o PDF receber resposta contextualizada e fontes visíveis.

### Etapa 4 — Implementar roteamento e ações — concluída

- Criar o classificador de intenção ou roteador.
- Implementar chamadas explícitas para as funções disponíveis.
- Reaproveitar a geração de questões atual.
- Adicionar uma atividade complementar, preferencialmente flashcards ou resumo.
- Mostrar qual ação será executada.

**Concluída quando:** pedidos em linguagem natural forem encaminhados às ações corretas, com parâmetros validados.

### Etapa 5 — Implementar o plano de estudo — concluída

- Capturar objetivo, prazo e disponibilidade diária.
- Identificar os temas do material com recuperação ou sumarização controlada.
- Gerar etapas com duração e atividade.
- Validar a saída com Pydantic e permitir que o usuário copie ou baixe o plano.

**Concluída quando:** um pedido de plano gerar uma sequência de etapas organizada e vinculada ao conteúdo do PDF.

### Etapa 6 — Aplicar estilos configuráveis — concluída

- Carregar os estilos do arquivo JSON.
- Disponibilizar seleção na interface.
- Incluir a instrução correspondente no prompt.
- Tratar arquivo ausente ou inválido com mensagem clara.

**Concluída quando:** trocar o estilo alterar o formato da explicação sem alterar a lógica das ações.

### Etapa 7 — Documentar a entrega — concluída

- Atualizar o README com as novas capacidades e limitações.
- Explicar a diferença entre a memória da sessão e o histórico no MariaDB.
- Descrever o roteamento, as funções disponíveis, o JSON e os schemas.
- Incluir um roteiro curto de demonstração.

**Concluída quando:** outra pessoa conseguir instalar, executar e entender o fluxo sem explicação adicional da equipe. O README foi atualizado; ainda falta a validação integrada da nova conversa com os provedores que serão usados na apresentação.

## 8. Critérios de conclusão da segunda entrega

- O usuário consegue conversar em linguagem natural sobre um PDF carregado.
- As respostas sobre o material apresentam fontes ou informam quando não há evidência suficiente.
- O sistema reconhece e executa pelo menos três ações: responder, gerar questões e montar plano de estudo. Uma atividade complementar pode contar como quarta ação.
- A conversa mantém histórico durante a sessão e pode ser reiniciada.
- Os estilos de explicação vêm de um JSON validado.
- Os resultados estruturados passam por validação antes de serem exibidos.
- O README explica funcionamento, execução, limitações e próximos passos.

## 9. Roteiro de demonstração

1. Carregar um PDF de aula.
2. Perguntar livremente sobre um conceito e mostrar a resposta com página/trecho de origem.
3. Pedir uma explicação passo a passo e mostrar a mudança de estilo.
4. Pedir questões sobre um tema e demonstrar o reaproveitamento do gerador atual.
5. Informar objetivo, prazo e tempo diário e pedir um plano de estudo.
6. Abrir uma nova sessão com o MariaDB ativo, reenviar o mesmo PDF e mostrar a recuperação da conversa.
7. Apresentar a opção de limpar o histórico desse PDF e as próximas etapas de acompanhamento pedagógico.

## 10. Resumo de prioridade

**Fazer nesta entrega:** chat livre, RAG com fontes, memória da sessão, roteamento limitado, questões, plano de estudo, uma atividade complementar e estilos de explicação configurados em JSON.

**Deixar para depois:** histórico de notas, envio de e-mail, biblioteca de vários PDFs, autenticação, publicação em nuvem e personalização baseada no desempenho longitudinal.
