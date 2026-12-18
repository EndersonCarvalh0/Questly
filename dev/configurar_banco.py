"""Cria as credenciais locais uma única vez, sem substituir configuração existente."""

import secrets
from pathlib import Path


def main():
    destino = Path(__file__).resolve().parents[1] / ".env.mariadb"
    try:
        with destino.open("x", encoding="utf-8") as arquivo:
            arquivo.write(
                "MARIADB_HOST=127.0.0.1\n"
                "MARIADB_PORT=3307\n"
                "MARIADB_DATABASE=questly\n"
                "MARIADB_USER=questly_app\n"
                f"MARIADB_PASSWORD={secrets.token_hex(32)}\n"
                f"MARIADB_ROOT_PASSWORD={secrets.token_hex(32)}\n"
            )
    except FileExistsError:
        print("A configuração existente em .env.mariadb foi preservada.")
    else:
        print("Credenciais locais criadas em .env.mariadb.")


if __name__ == "__main__":
    main()
