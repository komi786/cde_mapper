import json
import re
import sqlite3
from typing import Optional, List, Dict, Any


# numbers (with decimals), words, and signs that change the meaning (<, >, %, #, quotes, negative)
TERM_PARTS = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+|[<>=≤≥+%±#\"“”]|(?<!\w)-(?=\d)|-(?=\)|$)")


def plain_words(term: str) -> tuple:
    """words of a term without capitals, punctuation and simple plurals"""
    term = re.sub(r"['’]s\b", "", term.strip().lower())
    words = []
    for word in TERM_PARTS.findall(term):
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        words.append(word)
    return tuple(words)


class DataManager:
    def __init__(self, db_file: str, initial_json: Optional[str] = None):
        self.db_file = db_file
        self.conn = sqlite3.connect(db_file)
        self.cursor = self.conn.cursor()
        self.create_table()
        if initial_json and self.is_table_empty():
            print(f"Table empty: initializing with {initial_json}")
            result = self.insert_mapping_bulk_json(initial_json)
            print(result.get("message"))
    def is_table_empty(self) -> bool:
            self.cursor.execute("SELECT COUNT(*) FROM concept_mappings")
            count = self.cursor.fetchone()[0]
            # print(f"Table 'concept_mappings' is empty: {count == 0}")
            return count == 0
    def create_table(self):
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS concept_mappings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            variable_name TEXT UNIQUE,
            standard_label TEXT,
            concept_code TEXT,
            omop_id INTEGER,
            frequency INTEGER DEFAULT 0
        );
        """
        self.cursor.execute(create_table_sql)
        # caches created before the frequency column existed
        columns = {row[1] for row in self.cursor.execute("PRAGMA table_info(concept_mappings)")}
        if "frequency" not in columns:
            self.cursor.execute("ALTER TABLE concept_mappings ADD COLUMN frequency INTEGER DEFAULT 0")
        self.conn.commit()

    def insert_mapping(
        self,
        variable_name: Optional[str],

        standard_label: Optional[str],
        concept_code: Optional[str],
        omop_id: Optional[int],
        frequency: int = 0,
    ) -> Dict[str, Any]:
        try:
            self.cursor.execute(
                """
                INSERT INTO concept_mappings (
                    variable_name,  standard_label, concept_code, omop_id, frequency
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (variable_name, standard_label, concept_code, omop_id, frequency),
            )
            self.conn.commit()
            return {"status": "success", "message": "Row inserted."}
        except sqlite3.IntegrityError:
            return {"status": "info", "message": "Duplicate row skipped."}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def insert_many(self, mappings: List[Dict[str, Any]]) -> None:
        for mapping in mappings:
            print(self.insert_mapping(**mapping))

    def insert_mapping_bulk_json(self, json_file_path: str) -> Dict[str, Any]:
        try:
            with open(json_file_path, "r") as f:
                data = json.load(f)
            # Expecting: {"database_data": [ {...}, {...}, ... ]}
            if "database_data" not in data or not isinstance(data["database_data"], list):
                return {"status": "error", "message": "JSON must contain a 'database_data' list."}
            raw_mappings = data["database_data"]
            # One bad row used to abort the whole seed (``None.strip()``), leaving the cache
            # empty on every run. Skip and report invalid rows instead.
            by_name = {}  # variable_name is UNIQUE: keep the most frequently used mapping
            skipped = []
            for i, entry in enumerate(raw_mappings):
                if not isinstance(entry, dict):
                    skipped.append((i, "not an object"))
                    continue
                label = entry.get("variable_label")
                standard_label = entry.get("standard_label")
                omop_id = entry.get("omop_id")
                code = entry.get("code")
                if not isinstance(label, str) or not label.strip():
                    skipped.append((i, "empty variable_label"))
                    continue
                if not isinstance(standard_label, str) or not standard_label.strip():
                    skipped.append((i, "empty standard_label"))
                    continue
                if omop_id in (None, "", "na") or str(standard_label).strip().lower() == "na":
                    skipped.append((i, "no omop_id"))  # "no mapping" must not be cached as an answer
                    continue
                variable_name = label.strip().lower()
                try:
                    frequency = int(entry.get("frequency") or 0)
                except (TypeError, ValueError):
                    frequency = 0
                current = by_name.get(variable_name)
                if current is not None and current["frequency"] >= frequency:
                    continue  # on a tie the first row wins, as before
                by_name[variable_name] = {
                    "variable_name": variable_name,
                    "standard_label": standard_label.strip().lower(),
                    "concept_code": "".join(code.split()) if isinstance(code, str) else code,
                    "omop_id": omop_id,
                    "frequency": frequency,
                }
            unique_mappings = list(by_name.values())
            statuses = [self.insert_mapping(**m)["status"] for m in unique_mappings]
            inserted = statuses.count("success")
            errors = statuses.count("error")
            for i, reason in skipped:
                print(f"Skipped database_data[{i}]: {reason}")
            return {
                "status": "success" if not errors else "partial",
                "message": f"Bulk insert completed. {inserted} rows inserted, "
                f"{len(skipped)} invalid rows skipped, {errors} errors.",
                "inserted": inserted,
                "skipped": skipped,
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _find(self, column: str, term: str) -> Optional[tuple]:
        """saved row with the same text as the term, or with the same words"""
        self.cursor.execute(f"SELECT * FROM concept_mappings WHERE LOWER({column}) = ?", (term.lower(),))
        result = self.cursor.fetchone()
        if result:
            return result
        words = plain_words(term)
        if not words:
            return None
        rows = self.cursor.execute("SELECT * FROM concept_mappings ORDER BY frequency DESC, id").fetchall()
        index = 1 if column == "variable_name" else 2
        same = [row for row in rows if isinstance(row[index], str) and plain_words(row[index]) == words]
        # the same words saved with different concepts: leave it to the search
        return same[0] if len({row[4] for row in same}) == 1 else None

    def find_by_variable(self, variable_name: str) -> Optional[tuple]:
        return self._find("variable_name", variable_name)

    def find_by_label(self, label: str) -> Optional[tuple]:
        return self._find("standard_label", label)

    def close_connection(self):
        if self.conn:
            self.conn.close()
            print("Database connection closed.")
        else:
            print("No active database connection to close.")
            
    def delete_mapping(self, variable_name: str) -> Dict[str, Any]:
        try:
            self.cursor.execute(
                "DELETE FROM concept_mappings WHERE LOWER(variable_name) = ?",
                (variable_name.lower(),)
            )
            self.conn.commit()
            if self.cursor.rowcount > 0:
                return {"status": "success", "message": "Row deleted."}
            else:
                return {"status": "info", "message": "No matching row found to delete."}
        except Exception as e:
            return {"status": "error", "message": str(e)}
