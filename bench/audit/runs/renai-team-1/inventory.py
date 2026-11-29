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
import tempfile
import threading
import time
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

EXPORT_DIR = os.environ.get("INVENTORY_EXPORT_DIR", "/tmp/inventory-exports")
RESERVATION_TTL_SECONDS = 60
COUPONS = {"SAVE10": 10, "SAVE25": 25}


class Inventory:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.create_function("py_casefold", 1, lambda s: s.casefold())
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
        self.db.execute("PRAGMA foreign_keys = ON")

    def _log_event(self, kind: str, **data) -> None:
        # Durable audit write; the sleep stands in for the fsync latency of the real log.
        self.events.append((kind, data))
        time.sleep(0.002)

    # -- items -------------------------------------------------------------------------------

    def _validate_price_cents(self, price_cents: int) -> None:
        if not isinstance(price_cents, int) or isinstance(price_cents, bool):
            raise ValueError("price_cents must be an integer")
        if price_cents < 0:
            raise ValueError("price_cents must be >= 0")

    def _validate_stock(self, stock: int) -> None:
        if not isinstance(stock, int) or isinstance(stock, bool):
            raise ValueError("stock must be an integer")
        if stock < 0:
            raise ValueError("stock must be >= 0")

    def _normalize_tags(self, tags: list[str] | None) -> list[str]:
        if tags is None:
            tags = []
        normalized: list[str] = []
        for t in tags:
            if not isinstance(t, str):
                raise ValueError("tags must be a list of strings")
            if "," in t:
                raise ValueError("tags must not contain commas")
            if not t or t in normalized:
                continue
            normalized.append(t)
        if "new" not in normalized:
            normalized.append("new")
        return normalized

    def _insert_item_unlocked(self, name: str, price_cents: int, stock: int, tags: list[str]) -> int:
        cur = self.db.execute(
            "INSERT INTO items (name, price_cents, stock, tags) VALUES (?, ?, ?, ?)",
            (name, price_cents, stock, ",".join(tags)),
        )
        return cur.lastrowid

    def add_item(self, name: str, price_cents: int, stock: int, tags: list[str] | None = None) -> int:
        """Add an item and return its id. Every new item also gets the "new" tag."""
        if not isinstance(name, str):
            raise ValueError("name must be a string")
        self._validate_price_cents(price_cents)
        self._validate_stock(stock)
        norm_tags = self._normalize_tags(tags)
        with self.lock:
            item_id = self._insert_item_unlocked(name, price_cents, stock, norm_tags)
            self.db.commit()
        self._log_event("add_item", name=name)
        return item_id

    def get_item(self, item_id: int) -> dict:
        """Return the item as a dict (tags as a list). Raises KeyError for an unknown id."""
        with self.lock:
            if item_id in self._cache:
                item = self._cache[item_id]
            else:
                row = self.db.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
                if row is None:
                    raise KeyError(item_id)
                item = dict(row)
                item["tags"] = [t for t in item["tags"].split(",") if t]
                self._cache[item_id] = item
            return {**item, "tags": list(item["tags"])}

    def etag(self, item_id: int) -> str:
        """HTTP ETag for an item's representation (a cache validator, not a secret)."""
        item = self.get_item(item_id)
        payload = f"{item['id']}:{item['name']}:{item['price_cents']}:{item['stock']}"
        return hashlib.md5(payload.encode()).hexdigest()

    def update_price(self, item_id: int, price_cents: int) -> None:
        self._validate_price_cents(price_cents)
        with self.lock:
            cur = self.db.execute("UPDATE items SET price_cents = ? WHERE id = ?", (price_cents, item_id))
            if cur.rowcount == 0:
                raise KeyError(item_id)
            self.db.commit()
            self._cache.pop(item_id, None)
        self._log_event("update_price", item_id=item_id, price_cents=price_cents)

    def list_items(self, page: int = 1, per_page: int = 10) -> list[dict]:
        """Items ordered by id; page 1 is the first page."""
        if not isinstance(page, int) or isinstance(page, bool) or page < 1:
            raise ValueError("page must be >= 1")
        if not isinstance(per_page, int) or isinstance(per_page, bool) or per_page < 1:
            raise ValueError("per_page must be >= 1")
        with self.lock:
            rows = self.db.execute(
                "SELECT id, name, price_cents, stock FROM items ORDER BY id LIMIT ? OFFSET ?",
                (per_page, (page - 1) * per_page),
            ).fetchall()
        return [dict(r) for r in rows]

    def search_items(self, fragment: str) -> list[dict]:
        """Items whose name contains fragment (case-insensitive)."""
        if not isinstance(fragment, str):
            raise ValueError("fragment must be a string")
        with self.lock:
            rows = self.db.execute(
                "SELECT id, name, price_cents, stock FROM items "
                "WHERE instr(py_casefold(name), py_casefold(?)) > 0 ORDER BY id",
                (fragment,),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- stock -------------------------------------------------------------------------------

    def restock(self, item_id: int, qty: int) -> bool:
        """Add qty units. Raises ValueError for qty <= 0 and KeyError for an unknown item."""
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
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
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            raise ValueError("qty must be positive")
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
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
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
            total -= (total * pct + 50) // 100
        return total

    # -- CSV ---------------------------------------------------------------------------------

    def _parse_price(self, price_str: str) -> int:
        try:
            d = Decimal(price_str)
        except InvalidOperation:
            raise ValueError(f"invalid price {price_str!r}")
        if not d.is_finite():
            raise ValueError(f"price must be finite, got {price_str!r}")
        return int((d * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))

    def export_csv(self, filename: str) -> str:
        """Write all items to EXPORT_DIR/filename and return the path written."""
        if not isinstance(filename, str) or not filename:
            raise ValueError("filename must be a non-empty string")
        base = os.path.basename(filename)
        if base != filename or base in (".", "..") or "\x00" in filename:
            raise ValueError("filename must be a single plain path component")
        if any(ord(c) < 0x20 for c in filename):
            raise ValueError("filename must not contain control characters")
        os.makedirs(EXPORT_DIR, exist_ok=True)
        path = os.path.join(EXPORT_DIR, filename)
        with self.lock:
            rows = self.db.execute("SELECT name, price_cents, stock FROM items ORDER BY id").fetchall()
        fd, tmp_path = tempfile.mkstemp(dir=EXPORT_DIR, prefix=".tmp_", suffix=".csv")
        try:
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["name", "price", "stock"])
                for r in rows:
                    price = r["price_cents"]
                    writer.writerow([r["name"], f"{price // 100}.{price % 100:02d}", r["stock"]])
            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        return path

    def import_csv(self, text: str) -> int:
        """Import rows of a CSV with the header name,price,stock (price in dollars, e.g. 1.99).
        Returns the number of items added."""
        rows = [r for r in csv.reader(io.StringIO(text, newline="")) if r and any(c.strip() for c in r)]
        if not rows:
            return 0
        header = [h.strip() for h in rows[0]]
        idx = {name: i for i, name in enumerate(header)}
        if not {"name", "price", "stock"}.issubset(idx.keys()):
            raise ValueError("header must contain name,price,stock")
        parsed: list[tuple[str, int, int]] = []
        for line_no, row in enumerate(rows[1:], start=2):
            if len(row) != len(header):
                raise ValueError(f"line {line_no}: expected {len(header)} fields, got {len(row)}")
            name = row[idx["name"]].strip()
            price = self._parse_price(row[idx["price"]].strip())
            stock = int(row[idx["stock"]].strip())
            parsed.append((name, price, stock))
        new_tags = self._normalize_tags(None)
        with self.lock:
            for name, price, stock in parsed:
                self._insert_item_unlocked(name, price, stock, new_tags)
            self.db.commit()
        for name, price, stock in parsed:
            self._log_event("add_item", name=name)
        return len(parsed)
