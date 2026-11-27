Both reviewers' traces found no failures in the proposed design. I'm rejecting one claim, that Python 3.12 switched sqlite3 to autocommit by default: it didn't, and `with self.db:` gives correct transactions in either mode anyway. I made one more change myself: the export-directory ownership check now also accepts root-owned directories, so a root-owned mounted volume still works.

FINDINGS:
```json
[
  {"title": "Overselling race in reserve (unlocked check-then-act, absolute stock write)", "location": "reserve", "severity": "critical", "explanation": "reserve reads stock, checks it, sleeps 2 ms in _log_event, then writes 'SET stock = <old - qty>' without holding self.lock. Two threads reserving 1 unit when stock=1 both pass the check, both write stock=0 and both insert a reservation, so the shop sells more than it has. The absolute write also wipes out concurrent restocks.", "fix": "Under self.lock, in one transaction: 'UPDATE items SET stock = stock - ? WHERE id = ? AND stock >= ?'. If rowcount is 0, raise KeyError for an unknown item or return None for short stock. Then insert the reservation, commit, and log after the commit outside the lock."},
  {"title": "SQL injection in search_items", "location": "search_items", "severity": "critical", "explanation": "The fragment is pasted into the SQL with an f-string. search_items(\"x' OR 1=1 --\") returns every row, and other payloads can read any table or break the query.", "fix": "Never build SQL from caller input. Use a fixed query (bound parameters if any are needed) and do the 'contains' match in Python."},
  {"title": "Path traversal / arbitrary file write in export_csv", "location": "export_csv", "severity": "high", "explanation": "os.path.join(EXPORT_DIR, filename) with '../x' escapes the directory, and with an absolute path like '/etc/cron.d/x' it ignores EXPORT_DIR completely. A request-controlled filename can therefore create or overwrite any file the service can write.", "fix": "Accept only a bare file name: reject '', '.', '..', NUL, path separators, and any name where os.path.basename(name) != name."},
  {"title": "Shared SQLite connection used outside the lock; failed writes leave transactions open", "location": "get_item, list_items, search_items, reserve, is_expired, order_total, export_csv, and every writer", "severity": "high", "explanation": "All threads share one connection, so they share one transaction. Unlocked reads can see another thread's uncommitted writes, and get_item can cache them. A commit by one thread commits another thread's half-finished work. If a statement fails inside a locked block, the open transaction is never rolled back, and the next thread's commit() makes it permanent.", "fix": "Hold self.lock for every statement and every cache access. Wrap each write in 'with self.db:' so it commits on success and rolls back on error. Never sleep or log while holding the lock."},
  {"title": "Item cache never invalidated (stale get_item and etag)", "location": "get_item, etag, update_price, restock, reserve", "severity": "high", "explanation": "update_price, restock and reserve change the row but leave _cache alone, so get_item keeps returning the old price and stock forever. etag stays the same, so HTTP clients keep stale representations. An unlocked reader can also write a pre-update row back into the cache after an update.", "fix": "Check the cache, read the DB and fill the cache all under self.lock, and drop the cache entry inside the same locked section as each write."},
  {"title": "get_item returns the cached dict itself", "location": "get_item", "severity": "medium", "explanation": "Callers get the cache's own dict and tags list. item['stock'] = 0 or item['tags'].append('x') by any caller corrupts what every other thread sees.", "fix": "Return a copy: a new dict with a new tags list."},
  {"title": "Mutable default argument, and caller's list mutated in add_item", "location": "add_item", "severity": "high", "explanation": "tags=[] is created once and tags.append('new') changes it, so each call without tags adds another 'new' (['new'], then ['new','new'], ...). A caller's own list is also changed. Tags containing ',' are split into several tags on read, and passing 'new' yourself gives a duplicate.", "fix": "Use tags=None and build a new list. Reject tags containing ',' and drop empty tags. Add 'new' only if it is missing."},
  {"title": "list_items skips the first page (off-by-one offset)", "location": "list_items", "severity": "high", "explanation": "OFFSET is page*per_page, so list_items(1) returns items 11-20 and items 1-10 can never be fetched. This breaks the 1-based pages in the docstring. page<=0 or per_page<=0 (LIMIT -1) also slips through and dumps the whole table.", "fix": "Use OFFSET (page-1)*per_page, and require page >= 1 and per_page >= 1."},
  {"title": "restock swallows its documented exceptions", "location": "restock", "severity": "high", "explanation": "A blanket 'except Exception: return None' turns the documented ValueError (qty <= 0) and KeyError (unknown item) into a None return, which is not even a bool. Callers can't tell a failed restock from a successful one, and DB errors are hidden too.", "fix": "Remove the try/except. Validate qty first, raise KeyError when rowcount is 0, return True on success."},
  {"title": "reserve accepts zero or negative quantities", "location": "reserve", "severity": "high", "explanation": "With qty=-5 the check 'stock < qty' passes and stock becomes stock+5, so any caller can create stock out of nothing. qty=0 creates empty reservations.", "fix": "Raise ValueError when qty is not a positive int, the same rule as restock."},
  {"title": "Reservation expiry mixes UTC and local time", "location": "reserve, is_expired", "severity": "high", "explanation": "reserve stores naive datetime.utcnow() (also deprecated since 3.12), but is_expired compares it with naive local datetime.now(). On a UTC+2 host every reservation counts as expired immediately; on a UTC-5 host one stays valid for about 5 hours instead of 60 s.", "fix": "Store datetime.now(timezone.utc).isoformat() and compare against datetime.now(timezone.utc). Treat old naive values as UTC."},
  {"title": "Coupon discount rounded wrongly (truncation and float arithmetic)", "location": "order_total", "severity": "medium", "explanation": "int(total - total*pct/100) truncates the discounted total instead of rounding the discount half-up. Examples: 994 with SAVE10 gives 894 (should be 895), 3 gives 2 (should be 3), 1 with SAVE25 gives 0 (should be 1). Float arithmetic also loses exactness on large totals.", "fix": "Use integer arithmetic only: discount = (total*pct + 50) // 100; total -= discount."},
  {"title": "import_csv corrupts prices with float conversion", "location": "import_csv", "severity": "high", "explanation": "int(float(price)*100) truncates binary floating-point error: '0.29' becomes 28 cents and '4.35' becomes 434 cents. Imported catalogues end up with wrong prices.", "fix": "Parse with decimal.Decimal, multiply by 100 and round half-up to an int. Reject non-finite or invalid values with ValueError."},
  {"title": "import_csv parses CSV by hand (quoted fields, header ignored, no round-trip)", "location": "import_csv", "severity": "medium", "explanation": "line.split(',') breaks on quoted fields, including the ones export_csv itself writes: a name like 'Bolts, 10mm' raises ValueError, and names with quotes or newlines get mangled. The first line is thrown away without checking that it is the name,price,stock header, so headerless input silently loses a row and reordered columns are misread.", "fix": "Use csv.reader over io.StringIO(text, newline=''). Strip a BOM, check the header (any column order), skip blank rows, and require exactly 3 fields per row."},
  {"title": "import_csv is not atomic", "location": "import_csv", "severity": "medium", "explanation": "Each row is committed on its own. If row 50 is bad, rows 1-49 stay in the database, the call raises, and the caller never gets the count. A retry then creates duplicates, and other threads can see a half-imported catalogue.", "fix": "Parse and validate every row first, then insert them all in one locked transaction, log after the commit, and return the count."},
  {"title": "add_order_line accepts bad quantities and checks the item through the cache, outside the lock", "location": "add_order_line", "severity": "medium", "explanation": "qty <= 0 is stored, so a negative line lowers order_total (it can even go negative). The item check goes through the unlocked cache and isn't atomic with the insert, and the declared foreign keys aren't enforced.", "fix": "Require qty >= 1. Check that the item exists and insert the line in the same locked transaction. Enable PRAGMA foreign_keys."},
  {"title": "Negative or non-integer prices and stock accepted", "location": "add_item, update_price", "severity": "medium", "explanation": "add_item('x', -500, 1) or update_price(id, -1) produces negative order totals. A float price like 1.5 is stored as REAL, which breaks the 'integer cents' rule; negative stock breaks the reservation logic.", "fix": "Validate that price_cents and stock are ints (not bool) and >= 0."},
  {"title": "search_items: LIKE wildcards and ASCII-only case-insensitivity", "location": "search_items", "severity": "medium", "explanation": "Even when parameterised, '%' and '_' in the fragment act as wildcards ('a_c' matches 'abc'). SQLite's LIKE only ignores case for ASCII, so 'ÄPFEL' does not find 'äpfel', which breaks the 'case-insensitive' docstring.", "fix": "Match in Python: fragment.casefold() in name.casefold(), over rows read under the lock, ordered by id."},
  {"title": "Predictable export directory in world-writable /tmp", "location": "export_csv / EXPORT_DIR", "severity": "medium", "explanation": "The default is a fixed /tmp path created with default permissions. Another local user can create /tmp/inventory-exports (or a symlink with that name) first, then read, swap or redirect the exports, or plant symlinks at the target file names.", "fix": "Create the directory with mode 0o700 and refuse one owned by another non-root user. Write to a mkstemp file (O_EXCL, mode 0600) and os.replace it into place; this replaces a planted symlink instead of following it."},
  {"title": "Export file handling: non-atomic write, platform encoding, float price formatting", "location": "export_csv", "severity": "low", "explanation": "Two concurrent exports to the same name interleave, and a crash leaves a truncated file. With no encoding given, a non-UTF-8 locale fails on or mangles non-ASCII names. Prices are formatted through float division.", "fix": "Write a temp file in the same directory and os.replace it into place. Use encoding='utf-8' and newline=''. Format cents with exact integer divmod."},
  {"title": "Audit event logged before the write", "location": "reserve", "severity": "low", "explanation": "The reserve event goes into the durable log before the UPDATE/INSERT/commit, so a failed or rolled-back reservation still appears in the audit trail. The log write also sits inside the race window.", "fix": "Log only after a successful commit, outside the DB lock."},
  {"title": "Foreign keys declared but not enforced", "location": "__init__", "severity": "low", "explanation": "SQLite ignores REFERENCES unless PRAGMA foreign_keys=ON is set per connection, so reservations and order lines pointing at missing items can be stored.", "fix": "Run 'PRAGMA foreign_keys = ON' right after connecting."}
]
```

FIXED FILE:
```python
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
```

**How this was checked:** I sent the first round to 8 subagents; one (the CSV specialist) returned nothing, but its ground was covered by the others and my own reading. My next three attempts to send the proposed file for review never ran because the command was too long. The review that did run got a condensed description of the fix, not the exact file above. Two reviewers traced about 25 docstring-based tests against it and found no failures. I followed the task's rules and did not run any code, so this file has not been executed or tested.

**Behaviour changes callers may notice:**
- **Bad input now raises errors.** Invalid quantities, prices, stock, pages and tags give `ValueError` or `TypeError`. Before, they were silently accepted.
- **Tags must be a list.** `add_item`'s default is now `tags=None`; calls look the same.
- **Exported files are owner-only (0600)** because of the temp-file write. Before, they were usually 0644, so anything that reads exports as a different user will break.
- **Export directory ownership.** An export directory owned by another non-root user is now refused.
- **Order totals use current prices.** Totals are still computed from each item's current price, not the price when the line was added. The docstrings don't say which is intended, so I didn't change it.