"""Diagnóstico por execução, sem enviar o histórico ou os PDFs."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.llm import get_modelo, listar_modelos_texto, testar_modelo
from src.providers import ids_modelos, lista_provedores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provedor", choices=lista_provedores(), default="nvidia")
    parser.add_argument("--todos", action="store_true", help="Consultar todo o catálogo de texto")
    args = parser.parse_args()
    modelos = ids_modelos(args.provedor)
    if args.todos:
        modelos = listar_modelos_texto(args.provedor)
    disponivel = False
    for modelo in dict.fromkeys([get_modelo(args.provedor), *modelos]):
        ok, detalhe = testar_modelo(args.provedor, modelo)
        print(f"[{'OK' if ok else 'falhou'}] {modelo} · {detalhe}", flush=True)
        disponivel |= ok
    return 0 if disponivel else 1


if __name__ == "__main__":
    raise SystemExit(main())
