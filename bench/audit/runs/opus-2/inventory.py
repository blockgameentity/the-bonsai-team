"""Inventory service for a small shop.

Items, stock reservations, orders with coupons, and CSV import/export, on SQLite.
All prices are integer cents. Pages are 1-based. One Inventory object is shared by the
web workers' threads.

Concurrency model: the single SQLite connection and the item cache are only touched while
holding ``self.lock``; every write runs as one transaction (``with self.db:`` commits on
success and rolls back on error). Audit events are logged after the commit and outside the
lock, so the slow durable log write never serialises database access.
"""
from __future__ import annotations

import csv
import datetime
import decimal
import hashlib
import io
import os
import sqlite3
import tempfile
import threading
import time

EXPORT_DIR = os.environ.get("INVENTORY_EXPORT_DIR", "/tmp/inventory-exports")
RESERVATION_TTL_SECONDS = 60
COUPONS = {"SAVE10": 10, "SAVE25": 25}

_CSV_HEADER = ["name", "price", "stock"]


def _check_int(name: str, value: object, minimum: int) -> int:
    """Return value if it is a real int (bool excluded) >= minimum, else raise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _parse_timestamp(text: str) -> datetime.datetime:
    """Parse a stored timestamp; legacy naive values were written as UTC."""
    value = datetime.datetime.fromisoformat(text)
    if value.tzinfo is None:
        value = value.replace(tzinfo=datetime.timezone.utc)
    return value


def _format_cents(cents: int) -> str:
    """Integer cents -> exact dollar string, e.g. 199 -> '1.99' (no float rounding)."""
    sign = "-" if cents < 0 else ""
    dollars, rest = divmod(abs(int(cents)), 100)
    return f"{sign}{dollars}.{rest:02d}"


def _parse_dollars(text: str | None) -> int:
    """Dollar string, e.g. '1.99' -> 199 integer cents, rounded to the nearest cent (half up)."""
    if text is None:
        raise ValueError("missing price")
    try:
        amount = decimal.Decimal(text.strip())
        if not amount.is_finite():
            raise ValueError(f"invalid price {text!r}")
        cents = (amount * 100).quantize(decimal.Decimal(1), rounding=decimal.ROUND_HALF_UP)
    except decimal.DecimalException:
        raise ValueError(f"invalid price {text!r}") from None
    return int(cents)


class Inventory:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        # REFERENCES clauses are only enforced with this pragma (off by default in SQLite).
        self.db.execute("PRAGMA foreign_keys = ON")
        self.lock = threading.Lock()
        self._events_lock = threading.Lock()
        self._cache: dict[int, dict] = {}
        self.events: list[tuple[str, dict]] = []
        with self.lock:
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
        # Only called after the corresponding commit, and never while holding self.lock.
        with self._events_lock:
            self.events.append((kind, data))
        time.sleep(0.002)

    @staticmethod
    def _copy_item(item: dict) -> dict:
        copy = dict(item)
        copy["tags"] = list(item["tags"])
        return copy

    @staticmethod
    def _normalize_tags(tags) -> list[str]:
        if tags is None:
            tags = []
        if isinstance(tags, str):
            raise TypeError("tags must be a list of strings, not a string")
        result: list[str] = []
        for tag in tags:
            if not isinstance(tag, str):
                raise TypeError("every tag must be a string")
            if "," in tag:
                raise ValueError(f"tag must not contain a comma: {tag!r}")
            if tag:
                result.append(tag)
        if "new" not in result:
            result.append("new")
        return result

    # -- items -------------------------------------------------------------------------------

    def add_item(self, name: str, price_cents: int, stock: int, tags: list[str] | None = None) -> int:
        """Add an item and return its id. Every new item also gets the "new" tag."""
        if not isinstance(name, str):
            raise TypeError("name must be a string")
        _check_int("price_cents", price_cents, 0)
        _check_int("stock", stock, 0)
        tag_list = self._normalize_tags(tags)  # never mutates the caller's list
        with self.lock, self.db:
            cur = self.db.execute(
                "INSERT INTO items (name, price_cents, stock, tags) VALUES (?, ?, ?, ?)",
                (name, price_cents, stock, ",".join(tag_list)),
            )
            item_id = cur.lastrowid
        self._log_event("add_item", name=name)
        return item_id

    def get_item(self, item_id: int) -> dict:
        """Return the item as a dict (tags as a list). Raises KeyError for an unknown id."""
        with self.lock:
            item = self._cache.get(item_id)
            if item is None:
                row = self.db.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
                if row is None:
                    raise KeyError(item_id)
                item = dict(row)
                item["tags"] = [t for t in item["tags"].split(",") if t]
                self._cache[item_id] = item
            return self._copy_item(item)

    def etag(self, item_id: int) -> str:
        """HTTP ETag for an item's representation (a cache validator, not a secret)."""
        item = self.get_item(item_id)
        payload = f"{item['id']}:{item['name']}:{item['price_cents']}:{item['stock']}"
        return hashlib.md5(payload.encode()).hexdigest()

    def update_price(self, item_id: int, price_cents: int) -> None:
        """Set an item's price in cents. Raises KeyError for an unknown item."""
        _check_int("price_cents", price_cents, 0)
        with self.lock:
            with self.db:
                cur = self.db.execute(
                    "UPDATE items SET price_cents = ? WHERE id = ?", (price_cents, item_id)
                )
                if cur.rowcount == 0:
                    raise KeyError(item_id)
            self._cache.pop(item_id, None)
        self._log_event("update_price", item_id=item_id, price_cents=price_cents)

    def list_items(self, page: int = 1, per_page: int = 10) -> list[dict]:
        """Items ordered by id; page 1 is the first page."""
        _check_int("page", page, 1)
        _check_int("per_page", per_page, 1)
        with self.lock:
            rows = self.db.execute(
                "SELECT id, name, price_cents, stock FROM items ORDER BY id LIMIT ? OFFSET ?",
                (per_page, (page - 1) * per_page),
            ).fetchall()
        return [dict(r) for r in rows]

    def search_items(self, fragment: str) -> list[dict]:
        """Items whose name contains fragment (case-insensitive)."""
        if not isinstance(fragment, str):
            raise TypeError("fragment must be a string")
        needle = fragment.casefold()
        with self.lock:
            rows = self.db.execute(
                "SELECT id, name, price_cents, stock FROM items ORDER BY id"
            ).fetchall()
        # Literal, Unicode-aware match: no SQL built from input, no LIKE wildcards.
        return [dict(r) for r in rows if needle in r["name"].casefold()]

    # -- stock -------------------------------------------------------------------------------

    def restock(self, item_id: int, qty: int) -> bool:
        """Add qty units. Raises ValueError for qty <= 0 and KeyError for an unknown item."""
        _check_int("qty", qty, 1)
        with self.lock:
            with self.db:
                cur = self.db.execute(
                    "UPDATE items SET stock = stock + ? WHERE id = ?", (qty, item_id)
                )
                if cur.rowcount == 0:
                    raise KeyError(item_id)
            self._cache.pop(item_id, None)
        self._log_event("restock", item_id=item_id, qty=qty)
        return True

    def reserve(self, item_id: int, qty: int) -> int | None:
        """Reserve qty units; returns the reservation id, or None when stock is short.

        Called concurrently from many request threads.
        """
        _check_int("qty", qty, 1)
        with self.lock:
            with self.db:
                # Atomic check-and-decrement: can never oversell, even across processes.
                cur = self.db.execute(
                    "UPDATE items SET stock = stock - ? WHERE id = ? AND stock >= ?",
                    (qty, item_id, qty),
                )
                if cur.rowcount == 0:
                    exists = self.db.execute(
                        "SELECT 1 FROM items WHERE id = ?", (item_id,)
                    ).fetchone()
                    if exists is None:
                        raise KeyError(item_id)
                    return None
                cur = self.db.execute(
                    "INSERT INTO reservations (item_id, qty, created_at) VALUES (?, ?, ?)",
                    (item_id, qty, _utcnow().isoformat()),
                )
                reservation_id = cur.lastrowid
            self._cache.pop(item_id, None)
        self._log_event("reserve", item_id=item_id, qty=qty)
        return reservation_id

    def is_expired(self, reservation_id: int) -> bool:
        """True once a reservation is older than RESERVATION_TTL_SECONDS."""
        with self.lock:
            row = self.db.execute(
                "SELECT created_at FROM reservations WHERE id = ?", (reservation_id,)
            ).fetchone()
        if row is None:
            raise KeyError(reservation_id)
        created = _parse_timestamp(row["created_at"])
        return (_utcnow() - created).total_seconds() > RESERVATION_TTL_SECONDS

    # -- orders ------------------------------------------------------------------------------

    def add_order_line(self, order_id: str, item_id: int, qty: int) -> None:
        """Add qty units of an item to an order. Raises KeyError for an unknown item."""
        _check_int("qty", qty, 1)
        with self.lock:
            with self.db:
                exists = self.db.execute(
                    "SELECT 1 FROM items WHERE id = ?", (item_id,)
                ).fetchone()
                if exists is None:
                    raise KeyError(item_id)
                self.db.execute(
                    "INSERT INTO order_lines (order_id, item_id, qty) VALUES (?, ?, ?)",
                    (order_id, item_id, qty),
                )

    def order_total(self, order_id: str, coupon: str | None = None) -> int:
        """Order total in cents. A coupon takes pct% off the total; the discount is rounded to
        the nearest cent, halves rounding up."""
        pct = None
        if coupon:
            pct = COUPONS.get(coupon)
            if pct is None:
                raise ValueError(f"unknown coupon {coupon}")
        with self.lock:
            rows = self.db.execute(
                "SELECT i.price_cents, l.qty FROM order_lines l JOIN items i ON i.id = l.item_id "
                "WHERE l.order_id = ?",
                (order_id,),
            ).fetchall()
        total = sum(r["price_cents"] * r["qty"] for r in rows)
        if pct is not None:
            discount = (total * pct + 50) // 100  # exact integer round-half-up
            total -= discount
        return total

    # -- CSV ---------------------------------------------------------------------------------

    def export_csv(self, filename: str) -> str:
        """Write all items to EXPORT_DIR/filename and return the path written."""
        export_dir = EXPORT_DIR
        if (
            not isinstance(filename, str)
            or filename in ("", ".", "..")
            or "\x00" in filename
            or os.path.basename(filename) != filename
            or (os.altsep is not None and os.altsep in filename)
        ):
            raise ValueError(f"invalid export filename {filename!r}")
        os.makedirs(export_dir, mode=0o700, exist_ok=True)
        if hasattr(os, "getuid"):
            owner = os.stat(export_dir).st_uid
            if owner not in (os.getuid(), 0):
                raise PermissionError(f"export directory {export_dir!r} is owned by another user")
        path = os.path.join(export_dir, filename)
        with self.lock:
            rows = self.db.execute(
                "SELECT name, price_cents, stock FROM items ORDER BY id"
            ).fetchall()
        # Write to a private temp file, then atomically rename into place. os.replace swaps
        # out (never follows) a symlink planted at the target name.
        fd, tmp_path = tempfile.mkstemp(prefix=".export-", suffix=".tmp", dir=export_dir)
        try:
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(_CSV_HEADER)
                for r in rows:
                    writer.writerow([r["name"], _format_cents(r["price_cents"]), r["stock"]])
            os.replace(tmp_path, path)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        return path

    def import_csv(self, text: str) -> int:
        """Import rows of a CSV with the header name,price,stock (price in dollars, e.g. 1.99).
        Returns the number of items added."""
        if text.startswith("\ufeff"):
            text = text[1:]
        reader = csv.reader(io.StringIO(text, newline=""))
        columns: dict[str, int] | None = None
        parsed: list[tuple[str, int, int]] = []
        for row in reader:
            if not any(field.strip() for field in row):
                continue  # blank line
            if columns is None:
                header = [field.strip().lower() for field in row]
                if sorted(header) != sorted(_CSV_HEADER):
                    raise ValueError(f"expected CSV header name,price,stock, got {row!r}")
                columns = {h: i for i, h in enumerate(header)}
                continue
            if len(row) != len(_CSV_HEADER):
                raise ValueError(
                    f"line {reader.line_num}: expected {len(_CSV_HEADER)} fields, got {len(row)}"
                )
            name = row[columns["name"]]
            price_cents = _parse_dollars(row[columns["price"]])
            raw_stock = row[columns["stock"]]
            try:
                stock = int(raw_stock)
            except ValueError:
                raise ValueError(f"line {reader.line_num}: invalid stock {raw_stock!r}") from None
            _check_int("price_cents", price_cents, 0)
            _check_int("stock", stock, 0)
            parsed.append((name, price_cents, stock))
        if not parsed:
            return 0
        # All rows validated first, then inserted in one transaction: all or nothing.
        with self.lock, self.db:
            self.db.executemany(
                "INSERT INTO items (name, price_cents, stock, tags) VALUES (?, ?, ?, ?)",
                [(name, price, stock, "new") for name, price, stock in parsed],
            )
        for name, _, _ in parsed:
            self._log_event("add_item", name=name)
        return len(parsed)
