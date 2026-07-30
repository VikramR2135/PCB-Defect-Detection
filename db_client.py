"""
database/db_client.py
------------------------
Module 8: Cloud Database.

Provides a single InspectionDatabase interface used by the UI, backed by
either:
    - Firebase Firestore (production / cloud), if credentials are present
      and config.USE_FIREBASE is True, or
    - A local SQLite database (database/local_inspections.db) as an
      always-available fallback for development, demos, or fully offline
      edge deployments (Jetson/RPi with no connectivity).

Switching backends never changes the calling code - `InspectionDatabase()`
picks the right backend automatically at construction time.

To use MySQL instead of Firebase/SQLite, implement a MySQLBackend class
with the same 4 methods (save_inspection, get_history, search_by_pcb_id,
get_by_id) and wire it in in InspectionDatabase.__init__.
"""

import json
import os
import sqlite3
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import List, Optional

import config
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class InspectionRecord:
    pcb_id: str
    inspection_date: str
    total_defects: int
    defect_types: List[str]
    result: str  # PASS / FAIL
    pdf_path: str
    annotated_image_path: str
    processing_time_seconds: float
    inspector_name: str = config.INSPECTOR_DEFAULT_NAME

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# Firestore backend
# --------------------------------------------------------------------------
class FirestoreBackend:
    def __init__(self, credentials_path: str, collection_name: str):
        import firebase_admin
        from firebase_admin import credentials, firestore

        if not firebase_admin._apps:
            cred = credentials.Certificate(credentials_path)
            firebase_admin.initialize_app(cred)
        self.db = firestore.client()
        self.collection_name = collection_name
        logger.info("Connected to Firebase Firestore.")

    def save_inspection(self, record: InspectionRecord) -> str:
        doc_ref = self.db.collection(self.collection_name).document()
        doc_ref.set(record.to_dict())
        return doc_ref.id

    def get_history(self, limit: int = 50) -> List[dict]:
        docs = (
            self.db.collection(self.collection_name)
            .order_by("inspection_date", direction="DESCENDING")
            .limit(limit)
            .stream()
        )
        return [d.to_dict() for d in docs]

    def search_by_pcb_id(self, pcb_id: str) -> List[dict]:
        docs = self.db.collection(self.collection_name).where("pcb_id", "==", pcb_id).stream()
        return [d.to_dict() for d in docs]


# --------------------------------------------------------------------------
# SQLite fallback backend
# --------------------------------------------------------------------------
class SQLiteBackend:
    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_schema()
        logger.info(f"Using local SQLite database fallback at {db_path}")

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_schema(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pcb_id TEXT NOT NULL,
                    inspection_date TEXT NOT NULL,
                    total_defects INTEGER NOT NULL,
                    defect_types TEXT NOT NULL,
                    result TEXT NOT NULL,
                    pdf_path TEXT,
                    annotated_image_path TEXT,
                    processing_time_seconds REAL,
                    inspector_name TEXT
                )
                """
            )
            conn.commit()

    def save_inspection(self, record: InspectionRecord) -> str:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO inspections
                (pcb_id, inspection_date, total_defects, defect_types, result,
                 pdf_path, annotated_image_path, processing_time_seconds, inspector_name)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.pcb_id,
                    record.inspection_date,
                    record.total_defects,
                    json.dumps(record.defect_types),
                    record.result,
                    record.pdf_path,
                    record.annotated_image_path,
                    record.processing_time_seconds,
                    record.inspector_name,
                ),
            )
            conn.commit()
            return str(cur.lastrowid)

    def get_history(self, limit: int = 50) -> List[dict]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM inspections ORDER BY inspection_date DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def search_by_pcb_id(self, pcb_id: str) -> List[dict]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM inspections WHERE pcb_id = ? ORDER BY inspection_date DESC", (pcb_id,)
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        d = dict(row)
        try:
            d["defect_types"] = json.loads(d["defect_types"])
        except (TypeError, ValueError):
            d["defect_types"] = []
        return d


# --------------------------------------------------------------------------
# Public façade
# --------------------------------------------------------------------------
class InspectionDatabase:
    """
    Auto-selecting database façade. Application code should only ever
    talk to this class, never to the backends directly.
    """

    def __init__(self):
        self.backend_name = "sqlite"
        self.backend = None

        if config.USE_FIREBASE and os.path.exists(config.FIREBASE_CREDENTIALS_PATH):
            try:
                self.backend = FirestoreBackend(
                    config.FIREBASE_CREDENTIALS_PATH, config.FIREBASE_COLLECTION_NAME
                )
                self.backend_name = "firestore"
            except Exception as exc:
                logger.error(f"Failed to initialize Firestore, falling back to SQLite: {exc}")

        if self.backend is None:
            self.backend = SQLiteBackend(config.LOCAL_DB_PATH)
            self.backend_name = "sqlite"

    def save_inspection(
        self,
        pcb_id: str,
        total_defects: int,
        defect_types: List[str],
        result: str,
        pdf_path: str,
        annotated_image_path: str,
        processing_time_seconds: float,
        inspector_name: str = config.INSPECTOR_DEFAULT_NAME,
    ) -> str:
        record = InspectionRecord(
            pcb_id=pcb_id,
            inspection_date=datetime.now().isoformat(timespec="seconds"),
            total_defects=total_defects,
            defect_types=defect_types,
            result=result,
            pdf_path=pdf_path,
            annotated_image_path=annotated_image_path,
            processing_time_seconds=processing_time_seconds,
            inspector_name=inspector_name,
        )
        record_id = self.backend.save_inspection(record)
        logger.info(f"Saved inspection record (id={record_id}, backend={self.backend_name})")
        return record_id

    def get_history(self, limit: int = 50) -> List[dict]:
        return self.backend.get_history(limit=limit)

    def search_by_pcb_id(self, pcb_id: str) -> List[dict]:
        return self.backend.search_by_pcb_id(pcb_id)
