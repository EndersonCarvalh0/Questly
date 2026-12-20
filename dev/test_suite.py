"""Verificação local do projeto. O modelo de linguagem é simulado."""
import argparse
import os
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mariadb", action="store_true", help="Incluir integração com o banco local migrado")
    args = parser.parse_args()
    testes = ["agent", "geracao", "validate", "cancelamento", "filtro_paginas",
              "tutor", "app", "performance", "chunking", "retrieval"]
    if args.mariadb:
        testes.extend(["mariadb", "contas", "recuperacao"])
    # Evita ler as chaves do .env ou iniciar chamadas ao Ollama da máquina.
    ambiente = {
        "PYTHON_DOTENV_DISABLED": "1", "GMAIL_USUARIO": "", "GMAIL_SENHA_APP": "",
        "LLM_PROVIDER": "nvidia", "LLM_API_KEY": "teste", "LLM_MODEL": "teste",
        "LLM_BASE_URL": "https://teste.invalid/v1", "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
    }
    with patch.dict(os.environ, ambiente), patch("urllib.request.urlopen", side_effect=OSError("offline")):
        for nome in testes:
            print(f"Executando {nome}", flush=True)
            import_module(f"dev.test_{nome}").main()
    print(f"{len(testes)} suítes concluídas com sucesso.")


if __name__ == "__main__":
    main()
