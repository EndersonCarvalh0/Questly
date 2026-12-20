"""Biblioteca por aluno. A busca por cosseno só considera os PDFs selecionados."""
import hashlib
from dataclasses import dataclass

import numpy as np
import pymupdf
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from src.chunking import Chunk, chunk_por_paginas, get_model
from src.database import Material, Passagem, Usuario, obter_engine
from src.embeddings import gerar_embedding_consulta
from src.ingest import extrair_paginas, validar_texto
from src.retrieval import Indice, Trecho


def _dono(perfil):
    return select(Usuario.id).where(Usuario.perfil == perfil).scalar_subquery()


def listar(perfil):
    with Session(obter_engine()) as db:
        return dict(db.execute(select(Material.hash_pdf, Material.nome)
                               .where(Material.usuario_id == _dono(perfil))
                               .order_by(Material.nome)).all())


def remover(perfil, chave):
    with Session(obter_engine()) as db, db.begin():
        db.execute(delete(Material).where(Material.usuario_id == _dono(perfil),
                                          Material.hash_pdf == chave))


def salvar(perfil, arquivo):
    dados = arquivo.getvalue()
    chave = hashlib.sha256(dados).hexdigest()
    if chave in listar(perfil):
        return chave
    paginas = extrair_paginas(dados)
    validar_texto(paginas)
    chunks, _ = chunk_por_paginas(paginas, max_tokens=250, sobreposicao=40)
    if not chunks:
        raise ValueError("Não encontrei trechos utilizáveis.")
    indice = Indice(get_model(), chunks)
    with Session(obter_engine()) as db, db.begin():
        from sqlalchemy.dialects.mysql import insert
        db.execute(insert(Usuario).values(perfil=perfil).on_duplicate_key_update(perfil=perfil))
        material = Material(usuario_id=db.scalar(select(Usuario.id).where(Usuario.perfil == perfil)),
                            hash_pdf=chave, nome=arquivo.name[:255], pdf=dados)
        db.add(material)
        db.flush()
        for i, (c, v) in enumerate(zip(chunks, indice.matriz, strict=True)):
            db.add(Passagem(material_id=material.id, posicao=i, texto=c.texto, paginas=c.paginas,
                            tokens=c.n_tokens, vetor=np.asarray(v, dtype="<f4").tobytes()))
    return chave


@dataclass
class Arquivo:
    name: str
    dados: bytes
    file_id: str
    partes: list

    def getvalue(self):
        return self.dados


def abrir(perfil, chaves):
    partes = []
    with Session(obter_engine()) as db, pymupdf.open() as conjunto:
        for chave in chaves:
            m = db.scalar(select(Material).where(Material.usuario_id == _dono(perfil),
                                                 Material.hash_pdf == chave))
            if m is None:
                raise ValueError("Material indisponível para este perfil.")
            with pymupdf.open(stream=m.pdf, filetype="pdf") as doc:
                partes.append((m.id, m.nome, len(conjunto), len(doc)))
                if len(chaves) > 1:
                    conjunto.insert_pdf(doc)
        if len(chaves) == 1:
            return Arquivo(m.nome, m.pdf, chaves[0], partes)
        identificador = hashlib.sha256("|".join(chaves).encode()).hexdigest()
        return Arquivo(" + ".join(p[1] for p in partes), conjunto.tobytes(), identificador, partes)


class IndiceBiblioteca(Indice):
    def __init__(self, perfil, partes):
        self.perfil = perfil
        self.model = get_model()
        self.chunks, self._posicoes, vetores = [], {}, []
        with Session(obter_engine()) as db:
            for mid, nome, inicio, _ in partes:
                consulta = (select(Passagem).join(Material)
                            .where(Material.usuario_id == _dono(perfil), Material.id == mid)
                            .order_by(Passagem.posicao))
                for p in db.scalars(consulta):
                    chunk = Chunk(p.texto, [n + inicio for n in p.paginas], p.tokens)
                    self.chunks.append(chunk)
                    self._posicoes[mid, p.posicao] = chunk
                    vetores.append(np.frombuffer(p.vetor, dtype="<f4"))
        if not vetores:
            raise ValueError("Reabra um PDF disponível na biblioteca.")
        self.matriz = np.stack(vetores)

    def buscar(self, consulta, top_k=3):
        v = gerar_embedding_consulta(self.model, consulta).astype("<f4").tobytes()
        distancia = func.vec_distance_cosine(Passagem.vetor, v)
        busca = (select(Passagem.material_id, Passagem.posicao, distancia).join(Material)
                 .where(Material.usuario_id == _dono(self.perfil),
                        Material.id.in_({m for m, _ in self._posicoes}))
                 .order_by(distancia, Passagem.material_id, Passagem.posicao).limit(top_k))
        with Session(obter_engine()) as db:
            return [Trecho(self._posicoes[m, i], 1.0 - d) for m, i, d in db.execute(busca)]
