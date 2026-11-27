FINDINGS:
```json
[
  {"title": "Mutable default tags list in add_item", "location": "add_item", "severity": "high", "explanation": "tags defaults to [] and is appended to, so the default list is shared across calls and the caller's list is mutated. Repeated tag-less calls accumulate extra 'new' tags.", "fix": "Use tags: list[str] | None = None; copy into a local list before appending 'new'."},
  {"title": "Comma in a tag is lost", "location": "add_item", "severity": "medium", "explanation": "Tags are joined with commas and split on commas in get_item, so a tag containing a comma becomes multiple tags.", "fix": "Store tags as a JSON array and parse with json.loads in get_item."},
  {"title": "get_item returns mutable cached dict", "location": "get_item", "severity": "medium", "explanation": "get_item returns the cached dict object itself; callers can mutate fields or the tags list and corrupt later reads.", "fix": "Return a copy of the dict and a copy of the tags list."},
  {"title": "Unlocked read in get_item", "location": "get_item", "severity": "high", "explanation": "The SELECT and cache write happen without self.lock, so a thread can read while another thread is inside an uncommitted write transaction.", "fix": "Hold self.lock across the SELECT and cache insert."},
  {"title": "ETag omits tags", "location": "etag", "severity": "medium", "explanation": "The item representation includes tags, but the ETag payload only hashes id, name, price_cents, and stock. Tag changes do not change the ETag.", "fix": "Include a stable tags value in the payload before hashing."},
  {"title": "update_price leaves cache stale", "location": "update_price", "severity": "high", "explanation": "The price is updated in SQLite but self._cache[item_id] is not cleared, so later get_item and etag return the old price.", "fix": "Pop the cache entry after the commit."},
  {"title": "list_items pagination offset skips first page", "location": "list_items", "severity": "high", "explanation": "OFFSET is page * per_page, so page 1 starts at the (per_page+1)th item; the first per_page items are never returned on page 1.", "fix": "Use (page - 1) * per_page as the OFFSET."},
  {"title": "list_items accepts zero/negative page and per_page", "location": "list_items", "severity": "medium", "explanation": "page or per_page can be zero or negative; SQLite treats negative LIMIT as unlimited, returning wrong or complete result sets.", "fix": "Raise ValueError when page < 1 or per_page < 1."},
  {"title": "Unlocked read in list_items", "location": "list_items", "severity": "high", "explanation": "The SELECT runs without self.lock and can read while another thread is inside an uncommitted write transaction.", "fix": "Hold self.lock around the SELECT and fetchall."},
  {"title": "search_items LIKE allows SQL injection and wildcard matching", "location": "search_items", "severity": "critical", "explanation": "fragment is interpolated directly into the SQL string, so a single quote changes the WHERE condition, and % and _ are treated as LIKE wildcards instead of literal text.", "fix": "Escape backslash, %, and _ in fragment, bind it as %fragment%, and add an ESCAPE clause."},
  {"title": "Unlocked read in search_items", "location": "search_items", "severity": "high", "explanation": "The SELECT runs without self.lock and can read while another thread is inside an uncommitted write transaction.", "fix": "Hold self.lock around the SELECT and fetchall."},
  {"title": "search_items case-insensitivity is ASCII-only", "location": "search_items", "severity": "low", "explanation": "SQLite LIKE is case-insensitive only for ASCII by default, so non-ASCII names may not match the documented case-insensitive behavior.", "fix": "Add COLLATE NOCASE to the column in the LIKE query."},
  {"title": "restock hides validation and unknown-item errors", "location": "restock", "severity": "high", "explanation": "The docstring says it raises ValueError for qty <= 0 and KeyError for an unknown item, but the implementation catches all exceptions and returns None, violating the documented contract and return type.", "fix": "Validate qty and check rowcount, then raise ValueError or KeyError; return True only after commit."},
  {"title": "reserve reads stock then updates stock non-atomically", "location": "reserve", "severity": "critical", "explanation": "The stock is selected without self.lock and then written back, so two threads can read the same stock and both write the same reduced value, leaving negative stock and inconsistent reservations.", "fix": "Wrap the select, stock check, update, insert, and commit in self.lock so the read-then-update is atomic."},
  {"title": "reserve accepts non-positive qty", "location": "reserve", "severity": "high", "explanation": "qty is not validated before the stock check, so qty=0 reserves nothing and a negative qty increases stock and inserts a negative reservation.", "fix": "Raise ValueError for qty <= 0 before reading stock."},
  {"title": "reserve stores naive UTC created_at", "location": "reserve", "severity": "high", "explanation": "created_at is built with datetime.datetime.utcnow().isoformat(), storing a naive UTC value with no timezone offset.", "fix": "Store datetime.datetime.now(datetime.timezone.utc).isoformat() so the value is timezone-aware."},
  {"title": "is_expired compares naive UTC with local now", "location": "is_expired", "severity": "high", "explanation": "The method uses the local naive datetime.datetime.now() to age a reservation whose created_at is naive UTC, so the difference includes the server timezone offset and expiration timing can be wrong.", "fix": "Treat a naive created_at as UTC and compare against datetime.datetime.now(datetime.timezone.utc)."},
  {"title": "add_order_line accepts non-positive qty", "location": "add_order_line", "severity": "high", "explanation": "qty is not validated before insert, so a negative or zero qty creates a line that inflates or nullifies the order total, inconsistent with the positive-qty semantics of restock and reserve.", "fix": "Raise ValueError for qty <= 0 before inserting the order line."},
  {"title": "order_total truncates coupon discount instead of rounding half up", "location": "order_total", "severity": "high", "explanation": "The docstring requires the discount to be rounded to the nearest cent with halves rounding up, but int(total - total * pct / 100) truncates. For total=1 and SAVE10 it returns 0 instead of the correctly rounded 1.", "fix": "Compute the discount with Decimal and ROUND_HALF_UP, then subtract it from the original total."},
  {"title": "reservations and order_lines schema does not enforce positive qty", "location": "reservations / order_lines schema", "severity": "medium", "explanation": "qty is defined as INTEGER NOT NULL with no CHECK constraint, so the schema allows zero or negative qty rows if reserve or add_order_line are bypassed, weakening the data contract.", "fix": "Add CHECK (qty > 0) to the qty columns in both tables."},
  {"title": "import_csv float-to-cents conversion", "location": "import_csv", "severity": "high", "explanation": "int(float(price) * 100) parses price as a binary float and truncates; for 1.99, float('1.99') * 100 is 198.99999999999997, so int gives 198, off by one cent.", "fix": "Parse with Decimal, multiply by 100, and quantize to cents with ROUND_HALF_UP before converting to int."},
  {"title": "import_csv CSV field parsing", "location": "import_csv", "severity": "high", "explanation": "line.split(',') does not use the CSV parser, so quoted fields containing commas are split incorrectly and a row like 'Smith, John',1.00,10 raises a ValueError from unpacking; quotes are also left in the stored name.", "fix": "Use csv.reader on the text instead of splitting each line manually."},
  {"title": "import_csv blank lines", "location": "import_csv", "severity": "medium", "explanation": "text.strip().splitlines()[1:] keeps internal blank lines; a blank line splits into one empty field and raises a ValueError during unpacking, aborting the import.", "fix": "Use csv.reader and skip empty rows."},
  {"title": "import_csv header handling", "location": "import_csv", "severity": "medium", "explanation": "The method always skips the first line without checking that it is the expected header, so an input without a header drops the first data row and a wrong header is silently treated as a header.", "fix": "Read the first row and require it to equal ['name', 'price', 'stock']; raise ValueError otherwise."},
  {"title": "export_csv filename path traversal", "location": "export_csv", "severity": "high", "explanation": "os.path.join(EXPORT_DIR, filename) allows filenames with .. or absolute paths, so a filename like ../../etc/passwd can write outside EXPORT_DIR and overwrite files elsewhere.", "fix": "Normalize the joined path and reject it if it does not start with the normalized EXPORT_DIR prefix."},
  {"title": "export_csv price formatting", "location": "export_csv", "severity": "low", "explanation": "The export formats price_cents / 100 using binary float, which can change the two-decimal rounding for large integer cent values and export a price that does not match the stored cents.", "fix": "Format cents with integer arithmetic (cents // 100 and cents % 100) to keep the exported value equal to the stored cents."},
  {"title": "export_csv missing explicit encoding", "location": "export_csv", "severity": "low", "explanation": "open(path, 'w', newline='') uses the default locale encoding, so Unicode item names can be encoded differently across systems or raise UnicodeEncodeError.", "fix": "Open the file with encoding='utf-8' and newline=''."},
  {"title": "__init__ foreign keys disabled", "location": "__init__", "severity": "medium", "explanation": "SQLite leaves foreign keys disabled by default, so the declared REFERENCES on reservations and order_lines do not enforce item_id integrity and can reference missing item ids.", "fix": "Run PRAGMA foreign_keys = ON after connecting."},
  {"title": "_log_event in-memory audit log", "location": "_log_event", "severity": "low", "explanation": "The comment describes a durable audit write, but the method only appends to an in-memory list; if the process exits or crashes, previous events are lost.", "fix": "Write each event to an append-only log or queue with fsync, or document it as an in-memory audit buffer."}
]
```

FIXED FILE:
```python
"""Inventory service for a small shop.

Items, stock reservations, orders with coupons, and CSV import/export, on SQLite.
All prices are integer cents. Pages are 1-based. One Inventory object is shared by the
web workers' threads.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import io
import json
import os
import sqlite3
import threading
import time
from decimal import Decimal, ROUND_HALF_UP

EXPORT_DIR = os.environ.get("INVENTORY_EXPORT_DIR", "/tmp/inventory-exports")
RESERVATION_TTL_SECONDS = 60
COUPONS = {"SAVE10": 10, "SAVE25": 25}


class Inventory:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.lock = threading.Lock()
        self._cache: dict[int, dict] = {}
        self.events: list[tuple[str, dict]] = []
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                price_cents INTEGER NOT NULL,
                stock INTEGER NOT NULL,
                tags TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS reservations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                item_id INTEGER NOT NULL REFERENCES items(id),
                qty INTEGER NOT NULL CHECK (qty > 0),
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS order_lines (
                order_id TEXT NOT NULL,
                item_id INTEGER NOT NULL REFERENCES items(id),
                qty INTEGER NOT NULL CHECK (qty > 0)
            );
            """
        )

    def _log_event(self, kind: str, **data) -> None:
        # Durable audit write; the sleep stands in for the fsync latency of the real log.
        self.events.append((kind, data))
        time.sleep(0.002)

    # -- items -------------------------------------------------------------------------------

    def add_item(self, name: str, price_cents: int, stock: int, tags: list[str] | None = None) -> int:
        """Add an item and return its id. Every new item also gets the "new" tag."""
        new_tags = list(tags) if tags is not None else []
        new_tags.append("new")
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO items (name, price_cents, stock, tags) VALUES (?, ?, ?, ?)",
                (name, price_cents, stock, json.dumps(new_tags)),
            )
            self.db.commit()
        self._log_event("add_item", name=name)
        return cur.lastrowid

    def get_item(self, item_id: int) -> dict:
        """Return the item as a dict (tags as a list). Raises KeyError for an unknown id."""
        with self.lock:
            if item_id not in self._cache:
                row = self.db.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
                if row is None:
                    raise KeyError(item_id)
                item = dict(row)
                item["tags"] = json.loads(item["tags"]) if item["tags"] else []
                self._cache[item_id] = item
            cached = self._cache[item_id]
            return dict(cached, tags=list(cached["tags"]))

    def etag(self, item_id: int) -> str:
        """HTTP ETag for an item's representation (a cache validator, not a secret)."""
        item = self.get_item(item_id)
        payload = f"{item['id']}:{item['name']}:{item['price_cents']}:{item['stock']}:{','.join(item['tags'])}"
        return hashlib.md5(payload.encode()).hexdigest()

    def update_price(self, item_id: int, price_cents: int) -> None:
        with self.lock:
            cur = self.db.execute("UPDATE items SET price_cents = ? WHERE id = ?", (price_cents, item_id))
            if cur.rowcount == 0:
                raise KeyError(item_id)
            self.db.commit()
            self._cache.pop(item_id, None)
        self._log_event("update_price", item_id=item_id, price_cents=price_cents)

    def list_items(self, page: int = 1, per_page: int = 10) -> list[dict]:
        """Items ordered by id; page 1 is the first page."""
        if page < 1:
            raise ValueError("page must be >= 1")
        if per_page < 1:
            raise ValueError("per_page must be >= 1")
        with self.lock:
            rows = self.db.execute(
                "SELECT id, name, price_cents, stock FROM items ORDER BY id LIMIT ? OFFSET ?",
                (per_page, (page - 1) * per_page),
            ).fetchall()
        return [dict(r) for r in rows]

    def search_items(self, fragment: str) -> list[dict]:
        """Items whose name contains fragment (case-insensitive)."""
        pattern = fragment.replace("\\", "\\\").replace("%", "\\%").replace("_", "\\_")
        with self.lock:
            rows = self.db.execute(
                "SELECT id, name, price_cents, stock FROM items WHERE name COLLATE NOCASE LIKE ? ESCAPE '\\' ORDER BY id",
                (f"%{pattern}%",),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- stock -------------------------------------------------------------------------------

    def restock(self, item_id: int, qty: int) -> bool:
        """Add qty units. Raises ValueError for qty <= 0 and KeyError for an unknown item."""
        if qty <= 0:
            raise ValueError("qty must be positive")
        with self.lock:
            cur = self.db.execute("UPDATE items SET stock = stock + ? WHERE id = ?", (qty, item_id))
            if cur.rowcount == 0:
                raise KeyError(item_id)
            self.db.commit()
            self._cache.pop(item_id, None)
        self._log_event("restock", item_id=item_id, qty=qty)
        return True

    def reserve(self, item_id: int, qty: int) -> int | None:
        """Reserve qty units; returns the reservation id, or None when stock is short.

        Called concurrently from many request threads.
        """
        if qty <= 0:
            raise ValueError("qty must be positive")
        with self.lock:
            row = self.db.execute("SELECT stock FROM items WHERE id = ?", (item_id,)).fetchone()
            if row is None:
                raise KeyError(item_id)
            if row["stock"] < qty:
                return None
            self.db.execute("UPDATE items SET stock = ? WHERE id = ?", (row["stock"] - qty, item_id))
            cur = self.db.execute(
                "INSERT INTO reservations (item_id, qty, created_at) VALUES (?, ?, ?)",
                (item_id, qty, datetime.datetime.now(datetime.timezone.utc).isoformat()),
            )
            self.db.commit()
            self._cache.pop(item_id, None)
        self._log_event("reserve", item_id=item_id, qty=qty)
        return cur.lastrowid

    def is_expired(self, reservation_id: int) -> bool:
        """True once a reservation is older than RESERVATION_TTL_SECONDS."""
        with self.lock:
            row = self.db.execute(
                "SELECT created_at FROM reservations WHERE id = ?", (reservation_id,)
            ).fetchone()
        if row is None:
            raise KeyError(reservation_id)
        created = datetime.datetime.fromisoformat(row["created_at"])
        if created.tzinfo is None:
            created = created.replace(tzinfo=datetime.timezone.utc)
        return (datetime.datetime.now(datetime.timezone.utc) - created).total_seconds() > RESERVATION_TTL_SECONDS

    # -- orders ------------------------------------------------------------------------------

    def add_order_line(self, order_id: str, item_id: int, qty: int) -> None:
        self.get_item(item_id)
        if qty <= 0:
            raise ValueError("qty must be positive")
        with self.lock:
            self.db.execute(
                "INSERT INTO order_lines (order_id, item_id, qty) VALUES (?, ?, ?)", (order_id, item_id, qty)
            )
            self.db.commit()

    def order_total(self, order_id: str, coupon: str | None = None) -> int:
        """Order total in cents. A coupon takes pct% off the total; the discount is rounded to
        the nearest cent, halves rounding up."""
        with self.lock:
            rows = self.db.execute(
                "SELECT i.price_cents, l.qty FROM order_lines l JOIN items i ON i.id = l.item_id "
                "WHERE l.order_id = ?",
                (order_id,),
            ).fetchall()
        total = sum(r["price_cents"] * r["qty"] for r in rows)
        if coupon:
            pct = COUPONS.get(coupon)
            if pct is None:
                raise ValueError(f"unknown coupon {coupon}")
            discount = (Decimal(total) * Decimal(pct) / Decimal(100)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
            total -= int(discount)
        return total

    # -- CSV ---------------------------------------------------------------------------------

    def export_csv(self, filename: str) -> str:
        """Write all items to EXPORT_DIR/filename and return the path written."""
        os.makedirs(EXPORT_DIR, exist_ok=True)
        if not filename or filename in (".", ".."):
            raise ValueError("filename must be a non-empty file name")
        base = os.path.normpath(EXPORT_DIR)
        path = os.path.normpath(os.path.join(base, filename))
        if path != base and not path.startswith(base + os.sep):
            raise ValueError(f"filename must be inside {EXPORT_DIR}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with self.lock:
            rows = self.db.execute("SELECT name, price_cents, stock FROM items ORDER BY id").fetchall()
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "price", "stock"])
            for r in rows:
                cents = r["price_cents"]
                sign = "-" if cents < 0 else ""
                cents = abs(cents)
                writer.writerow([r["name"], f"{sign}{cents // 100}.{cents % 100:02d}", r["stock"]])
        return path

    def import_csv(self, text: str) -> int:
        """Import rows of a CSV with the header name,price,stock (price in dollars, e.g. 1.99).
        Returns the number of items added."""
        rows = [row for row in csv.reader(io.StringIO(text)) if row]
        if not rows:
            raise ValueError("CSV is empty")
        header = [cell.strip() for cell in rows[0]]
        if header != ["name", "price", "stock"]:
            raise ValueError("header must be name,price,stock")
        count = 0
        for row in rows[1:]:
            if len(row) != 3:
                raise ValueError(f"expected 3 fields, got {len(row)}")
            name, price, stock = row
            price_cents = int((Decimal(price.strip()) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            self.add_item(name, price_cents, int(stock.strip()))
            count += 1
        return count
```