"""Persistent, locally authoritative simulator object types."""
from contextlib import closing
import json
import sqlite3

from .profiles import positive


class Catalog:
    def __init__(self, path, seeds):
        """Open or initialize the legacy SQLite catalog and seed a fresh database.

        Seed sizes arrive in meters and are stored in millimeters. An existing catalog retains its
        object types and instances.
        """
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1, 2):
                raise ValueError(f"Unsupported object catalog version {version}")
            db.execute("""CREATE TABLE IF NOT EXISTS object_types (
                id TEXT PRIMARY KEY, shape TEXT NOT NULL, size TEXT NOT NULL,
                color TEXT NOT NULL, mass_g REAL, source TEXT NOT NULL,
                revision INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )""")
            # Seed defaults only when the catalog has no versioned schema.
            if version == 0:
                db.executemany(
                    "INSERT INTO object_types (id,shape,size,color,mass_g,source) VALUES (?,?,?,?,?,?)",
                    [(name, name, json.dumps([x * 1000 for x in size]), json.dumps(color), 65, "simulated")
                     for name, (size, color) in seeds.items()])
            db.execute("""CREATE TABLE IF NOT EXISTS object_instances (
                id INTEGER PRIMARY KEY, type_id TEXT NOT NULL REFERENCES object_types(id),
                position TEXT NOT NULL, rotation TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )""")
            db.execute("PRAGMA user_version=2")

    def entries(self):
        """Return stored types by name with shape, dimensions in millimeters, RGB, mass in grams and revision.
        """
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT id, shape, size, color, mass_g, revision FROM object_types ORDER BY id")
            return {name: (shape, tuple(json.loads(size)), tuple(json.loads(color)), mass, rev)
                    for name, shape, size, color, mass, rev in rows}

    def resize(self, name, size, expected_revision):
        """Update one type's millimeter dimensions if its stored revision matches expected_revision.

        Validate the shape dimensions and raise ValueError for a stale revision.
        """
        with closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute("SELECT shape FROM object_types WHERE id=?", (name,)).fetchone()
            if row is None:
                raise ValueError("Unknown object type")
            self.validate_size(row[0], size)
            # The revision check and update share one SQL statement to prevent stale writes.
            cursor = db.execute("""UPDATE object_types SET size=?, revision=revision+1,
                updated_at=CURRENT_TIMESTAMP WHERE id=? AND revision=?""",
                                (json.dumps(size), name, expected_revision))
            if cursor.rowcount != 1:
                raise ValueError("Object catalog changed. Reopen the editor and retry.")

    @staticmethod
    def validate_size(shape, size):
        """Validate three millimeter dimensions against supported sizes and shape constraints."""
        if len(size) != 3:
            raise ValueError("Enter width, length and height")
        for dimension in size:
            if not 15 <= positive(dimension, "object dimension") <= 160:
                raise ValueError("Simulator dimensions must be between 15 and 160 mm")
        if (shape in ("Cube", "Ball") and len(set(size)) != 1
                or shape == "Cylinder" and size[0] != size[1]):
            raise ValueError("Use equal cube/ball dimensions or equal cylinder width and length")

    def create(self, name, shape, size, color, mass):
        """Insert a named simulator type with dimensions in millimeters, normalized RGB and mass in grams.

        Reject duplicate names and invalid geometry.
        """
        name = name.strip()
        if not name or len(name) > 80:
            raise ValueError("Enter a catalog name of 1 to 80 characters")
        if shape not in ("Cube", "Ball", "Cylinder", "Block"):
            raise ValueError("Unknown object shape")
        self.validate_size(shape, size)
        if len(color) != 3 or any(not 0 <= channel <= 1 for channel in color):
            raise ValueError("Invalid RGB color")
        positive(mass, "object mass")
        with closing(sqlite3.connect(self.path)) as db, db:
            result = db.execute("""INSERT OR IGNORE INTO object_types (id,shape,size,color,mass_g,source)
                VALUES (?,?,?,?,?,?)""", (name, shape, json.dumps(size), json.dumps(color), mass, "simulated"))
            if not result.rowcount:
                raise ValueError("Catalog name already exists")

    def delete(self, name):
        """Delete a type by name only if no stored instance refers to it."""
        with closing(sqlite3.connect(self.path)) as db, db:
            # Enable foreign-key checks explicitly for this SQLite connection.
            db.execute("PRAGMA foreign_keys=ON")
            try:
                db.execute("DELETE FROM object_types WHERE id=?", (name,))
            except sqlite3.IntegrityError as exc:
                raise ValueError("Remove instances of this object type before deleting it") from exc

    def instances(self):
        """Return stored instance IDs mapped to their type, position and rotation.

        Decode the stored pose vectors from JSON.
        """
        with closing(sqlite3.connect(self.path)) as db:
            return {key: (kind, json.loads(position), json.loads(rotation))
                    for key, kind, position, rotation in db.execute(
                        "SELECT id,type_id,position,rotation FROM object_instances ORDER BY id")}

    def save_instance(self, key, name, position, rotation):
        """Insert an instance or update its stored pose and revision when its ID already exists.

        The original type ID is retained on pose updates.
        """
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("""INSERT INTO object_instances (id,type_id,position,rotation) VALUES (?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET position=excluded.position, rotation=excluded.rotation,
                revision=revision+1, updated_at=CURRENT_TIMESTAMP""",
                       (key, name, json.dumps(position), json.dumps(rotation)))

    def remove_instance(self, key):
        """Delete a stored instance by ID and retain its catalog type."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM object_instances WHERE id=?", (key,))
