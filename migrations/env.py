from alembic import context

from src.database import Base, Vetor, obter_engine

engine = obter_engine()
engine.dialect.ischema_names = {**engine.dialect.ischema_names, "vector": Vetor}
if context.is_offline_mode():
    context.configure(url=engine.url, target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
