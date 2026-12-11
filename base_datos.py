"""Almacenamiento de los datos en MongoDB."""
import os

from pymongo import MongoClient
from pymongo.errors import ServerSelectionTimeoutError


class BaseDatosMongo:
    def __init__(self, nombre_bd="cdmx_vialidad_db"):
        # Local por defecto; para MongoDB Atlas se define la variable de entorno MONGO_URI
        uri = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
        self.cliente = MongoClient(uri, serverSelectionTimeoutMS=5000)
        try:
            self.cliente.server_info()  # prueba la conexión
        except ServerSelectionTimeoutError:
            raise ConnectionError("No se pudo conectar a MongoDB. Revisa que el servicio esté "
                                  "activo o usa la opción --sin-mongo.")

        self.db = self.cliente[nombre_bd]
        self.col_incidentes = self.db["incidentes"]
        self.col_alcaldias = self.db["alcaldias_info"]

    def guardar_incidentes(self, incidentes):
        """Borra los incidentes anteriores y guarda los nuevos."""
        self.col_incidentes.delete_many({})
        documentos = [inc.to_dict() for inc in incidentes]
        self.col_incidentes.insert_many(documentos)
        return len(documentos)

    def guardar_alcaldias(self, alcaldias):
        self.col_alcaldias.delete_many({})
        self.col_alcaldias.insert_many([dict(a) for a in alcaldias])
        return len(alcaldias)

    def obtener_incidentes(self):
        return list(self.col_incidentes.find({}, {"_id": 0}))

    def obtener_alcaldias(self):
        return list(self.col_alcaldias.find({}, {"_id": 0}))

    def top_alcaldias(self, limite=5):
        """Alcaldías con más incidentes, usando una agregación de MongoDB."""
        pipeline = [
            {"$group": {"_id": "$alcaldia", "total": {"$sum": 1}}},
            {"$sort": {"total": -1}},
            {"$limit": limite},
        ]
        return list(self.col_incidentes.aggregate(pipeline))

    def cerrar(self):
        self.cliente.close()
