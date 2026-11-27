FINDINGS:
```json
[
  {
    "title": "Mutable default tags list is mutated",
    "location": "add_item",
    "severity": "high",
    "explanation": "tags defaults to [] and tags.append('new') mutates the caller's list.",
    "fix": "Copy the argument with tags = list(tags) before appending."
  },
  {
    "title": "Duplicate new tag possible",
    "location": "add_item",
    "severity": "low",
    "explanation": "If the caller already passes 'new', the item receives two 'new' tags.",
    "fix": "Append 'new' only when it is absent from tags."
  },
  {
    "title": "Item cache becomes stale",
    "location": "get_item, update_price, restock, reserve",
    "severity": "high",
    "explanation": "get_item caches item dicts, but update_price, restock, and reserve change price or stock without updating the cache.",
    "fix": "Refresh the cache after writes and return fresh copies from get_item."
  },
  {
    "title": "get_item returns cached mutable dict",
    "location": "get_item",
    "severity": "medium",
    "explanation": "Callers can mutate the returned dict or its tags list, corrupting the shared cache entry.",
    "fix": "Return a copy of the cached item with a new tags list."
  },
  {
    "title": "ETag omits tags",
    "location": "etag",
    "severity": "low",
    "explanation": "The ETag payload covers id, name, price, and stock but not tags, which are part of the item representation.",
    "fix": "Include the tags list in the hashed ETag payload."
  },
  {
    "title": "list_items page offset is wrong",
    "location": "list_items",
    "severity": "critical",
    "explanation": "OFFSET uses page * per_page, so page 1 skips the first per_page items.",
    "fix": "Use (page - 1) * per_page for OFFSET."
  },
  {
    "title": "list_items invalid page values are not normalized",
    "location": "list_items",
    "severity": "low",
    "explanation": "page <= 0 can produce a negative offset, and per_page <= 0 can return empty or too many rows.",
    "fix": "Normalize page to 1 and return [] when per_page <= 0."
  },
  {
    "title": "search_items builds SQL with f-string",
    "location": "search_items",
    "severity": "critical",
    "explanation": "fragment is interpolated into the LIKE pattern, allowing SQL/LIKE injection and changed matching.",
    "fix": "Use a parameterized LIKE pattern."
  },
  {
    "title": "search_items does not escape LIKE metacharacters",
    "location": "search_items",
    "severity": "medium",
    "explanation": "A literal fragment containing % or _ is treated as a wildcard instead of literal text.",
    "fix": "Escape backslashes, %, and _ in the fragment before wrapping it in %...%."
  },
  {
    "title": "restock swallows exceptions and returns None",
    "location": "restock",
    "severity": "critical",
    "explanation": "The docstring says ValueError for qty <= 0 and KeyError for an unknown item, but the broad except returns None for all errors.",
    "fix": "Validate qty first, then raise ValueError or KeyError directly and return True on success."
  },
  {
    "title": "reserve stock check and update are not atomic",
    "location": "reserve",
    "severity": "critical",
    "explanation": "Two threads can read the same stock, both pass the short-stock check, and both decrement, over-reserving inventory.",
    "fix": "Perform the stock read, check, update, and reservation insert under self.lock."
  },
  {
    "title": "Reservation timestamps mix UTC and local time",
    "location": "reserve, is_expired",
    "severity": "medium",
    "explanation": "reserve stores datetime.utcnow(), a naive UTC time, while is_expired compares with datetime.now(), naive local time.",
    "fix": "Store and compare timezone-aware UTC datetimes."
  },
  {
    "title": "order_total discount rounding is truncated",
    "location": "order_total",
    "severity": "high",
    "explanation": "int(total - total * pct / 100) truncates the discounted total instead of rounding the discount to the nearest cent with halves up.",
    "fix": "Compute the discount with Decimal and ROUND_HALF_UP, then subtract it from the total."
  },
  {
    "title": "export_csv filename can escape EXPORT_DIR",
    "location": "export_csv",
    "severity": "high",
    "explanation": "os.path.join(EXPORT_DIR, filename) uses the caller filename directly, so '../' can write outside the export directory.",
    "fix": "Use os.path.basename(filename) and reject empty names."
  },
  {
    "title": "export_csv writes price with float formatting",
    "location": "export_csv",
    "severity": "low",
    "explanation": "The price is formatted as price_cents / 100 with :.2f, relying on float representation for integer cents.",
    "fix": "Format cents using integer arithmetic to produce exact two-decimal dollar text."
  },
  {
    "title": "export_csv does not specify file encoding",
    "location": "export_csv",
    "severity": "low",
    "explanation": "open uses the locale default encoding, which can vary between environments.",
    "fix": "Open the file with encoding='utf-8'."
  },
  {
    "title": "import_csv splits on raw commas",
    "location": "import_csv",
    "severity": "high",
    "explanation": "line.split(',') breaks when item names contain commas or when CSV fields are quoted.",
    "fix": "Parse the text with csv.reader."
  },
  {
    "title": "import_csv converts dollars to cents with float",
    "location": "import_csv",
    "severity": "high",
    "explanation": "int(float(price) * 100) can turn 1.99 into 198 because of binary floating point.",
    "fix": "Use Decimal to convert the price to integer cents."
  },
  {
    "title": "import_csv mishandles blank or short rows",
    "location": "import_csv",
    "severity": "low",
    "explanation": "Only the header is skipped, so blank or short rows can cause unrelated parsing errors.",
    "fix": "Skip blank rows and rows with fewer than three fields."
  },
  {
    "title": "DB reads are not serialized with writes",
    "location": "get_item, list_items, search_items, order_total, export_csv",
    "severity": "medium",
    "explanation": "One SQLite connection is shared by many threads, but several methods execute queries without self.lock, allowing unserialized read/write interleaving.",
    "fix": "Execute DB reads under self.lock."
  }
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
        self.lock = threading.RLock()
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
                qty INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS order_lines (
                order_id TEXT NOT NULL,
                item_id INTEGER NOT NULL REFERENCES items(id),
                qty INTEGER NOT NULL
            );
            """
        )

    def _log_event(self, kind: str, **data) -> None:
        # Durable audit write; the sleep stands in for the fsync latency of the real log.
        self.events.append((kind, data))
        time.sleep(0.002)

    @staticmethod
    def _tags_to_list(tags: str) -> list[str]:
        return [t for t in tags.split(",") if t]

    @staticmethod
    def _format_price_cents(cents: int) -> str:
        sign = "-" if cents < 0 else ""
        cents = abs(cents)
        return f"{sign}{cents // 100}.{cents % 100:02d}"

    def _refresh_item(self, item_id: int) -> None:
        row = self.db.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            self._cache.pop(item_id, None)
        else:
            item = dict(row)
            item["tags"] = self._tags_to_list(item["tags"])
            self._cache[item_id] = item

    # -- items -------------------------------------------------------------------------------

    def add_item(self, name: str, price_cents: int, stock: int, tags: list[str] = []) -> int:
        """Add an item and return its id. Every new item also gets the "new" tag."""
        tags = list(tags)
        if "new" not in tags:
            tags.append("new")
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO items (name, price_cents, stock, tags) VALUES (?, ?, ?, ?)",
                (name, price_cents, stock, ",".join(tags)),
            )
            self.db.commit()
            self._cache[cur.lastrowid] = {
                "id": cur.lastrowid,
                "name": name,
                "price_cents": price_cents,
                "stock": stock,
                "tags": tags,
            }
        self._log_event("add_item", name=name)
        return cur.lastrowid

    def get_item(self, item_id: int) -> dict:
        """Return the item as a dict (tags as a list). Raises KeyError for an unknown id."""
        with self.lock:
            cached = self._cache.get(item_id)
            if cached is not None:
                return {**cached, "tags": list(cached["tags"])}
            row = self.db.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            if row is None:
                raise KeyError(item_id)
            item = dict(row)
            item["tags"] = self._tags_to_list(item["tags"])
            self._cache[item_id] = item
            return {**item, "tags": list(item["tags"])}

    def etag(self, item_id: int) -> str:
        """HTTP ETag for an item's representation (a cache validator, not a secret)."""
        item = self.get_item(item_id)
        payload = (
            f"{item['id']}:{item['name']}:{item['price_cents']}:{item['stock']}:"
            f"{','.join(item['tags'])}"
        )
        return hashlib.md5(payload.encode()).hexdigest()

    def update_price(self, item_id: int, price_cents: int) -> None:
        with self.lock:
            cur = self.db.execute(
                "UPDATE items SET price_cents = ? WHERE id = ?", (price_cents, item_id)
            )
            if cur.rowcount == 0:
                raise KeyError(item_id)
            self.db.commit()
            self._refresh_item(item_id)
        self._log_event("update_price", item_id=item_id, price_cents=price_cents)

    def list_items(self, page: int = 1, per_page: int = 10) -> list[dict]:
        """Items ordered by id; page 1 is the first page."""
        if page < 1:
            page = 1
        if per_page <= 0:
            return []
        with self.lock:
            rows = self.db.execute(
                "SELECT id, name, price_cents, stock FROM items ORDER BY id LIMIT ? OFFSET ?",
                (per_page, (page - 1) * per_page),
            ).fetchall()
        return [dict(r) for r in rows]

    def search_items(self, fragment: str) -> list[dict]:
        """Items whose name contains fragment (case-insensitive)."""
        escaped = fragment.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        with self.lock:
            rows = self.db.execute(
                "SELECT id, name, price_cents, stock FROM items WHERE name LIKE ? ESCAPE '\\' ORDER BY id",
                (pattern,),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- stock -------------------------------------------------------------------------------

    def restock(self, item_id: int, qty: int) -> bool:
        """Add qty units. Raises ValueError for qty <= 0 and KeyError for an unknown item."""
        if qty <= 0:
            raise ValueError("qty must be positive")
        with self.lock:
            cur = self.db.execute(
                "UPDATE items SET stock = stock + ? WHERE id = ?", (qty, item_id)
            )
            if cur.rowcount == 0:
                raise KeyError(item_id)
            self.db.commit()
            self._refresh_item(item_id)
        self._log_event("restock", item_id=item_id, qty=qty)
        return True

    def reserve(self, item_id: int, qty: int) -> int | None:
        """Reserve qty units; returns the reservation id, or None when stock is short.

        Called concurrently from many request threads.
        """
        with self.lock:
            row = self.db.execute("SELECT stock FROM items WHERE id = ?", (item_id,)).fetchone()
            if row is None:
                raise KeyError(item_id)
            if row["stock"] < qty:
                return None
            self.db.execute("UPDATE items SET stock = stock - ? WHERE id = ?", (qty, item_id))
            cur = self.db.execute(
                "INSERT INTO reservations (item_id, qty, created_at) VALUES (?, ?, ?)",
                (item_id, qty, datetime.datetime.now(datetime.timezone.utc).isoformat()),
            )
            self.db.commit()
            self._refresh_item(item_id)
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
        with self.lock:
            self.db.execute(
                "INSERT INTO order_lines (order_id, item_id, qty) VALUES (?, ?, ?)",
                (order_id, item_id, qty),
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
            discount = (Decimal(total) * Decimal(pct) / Decimal(100)).quantize(
                Decimal("1"), rounding=ROUND_HALF_UP
            )
            total -= int(discount)
        return total

    # -- CSV ---------------------------------------------------------------------------------

    def export_csv(self, filename: str) -> str:
        """Write all items to EXPORT_DIR/filename and return the path written."""
        safe_name = os.path.basename(filename)
        if not safe_name:
            raise ValueError("filename must not be empty")
        os.makedirs(EXPORT_DIR, exist_ok=True)
        path = os.path.join(EXPORT_DIR, safe_name)
        with self.lock:
            rows = self.db.execute("SELECT name, price_cents, stock FROM items ORDER BY id").fetchall()
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "price", "stock"])
            for r in rows:
                writer.writerow([r["name"], self._format_price_cents(r["price_cents"]), r["stock"]])
        return path

    def import_csv(self, text: str) -> int:
        """Import rows of a CSV with the header name,price,stock (price in dollars, e.g. 1.99).
        Returns the number of items added."""
        count = 0
        reader = csv.reader(io.StringIO(text.strip()))
        first = True
        for row in reader:
            if first:
                first = False
                continue
            if not row or not row[0].strip():
                continue
            if len(row) < 3:
                continue
            name = row[0].strip()
            price = row[1].strip()
            stock = row[2].strip()
            price_cents = int(
                (Decimal(price) * Decimal(100)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
            )
            self.add_item(name, price_cents, int(stock))
            count += 1
        return count
```