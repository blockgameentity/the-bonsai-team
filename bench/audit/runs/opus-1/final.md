I've finished the review. I sent the work out in two rounds: six subagents on separate defect areas, then three more to check my proposed fix for races, export security and the rounding/parsing maths. I checked every claim myself and discarded a few wrong ones, such as one subagent's discount formula `(total*(100-pct)+50)//100`, which rounds halves the wrong way. Nothing was executed: this file was checked by reading the code and working examples by hand, not by running tests.

FINDINGS:
```json
[
  {"title": "Race condition in reserve(): non-atomic check-then-write without the lock (oversell / lost updates)", "location": "reserve", "severity": "critical", "explanation": "reserve() reads stock, checks it, sleeps ~2 ms in _log_event, then writes 'stock = <value read earlier> - qty'. None of this holds self.lock. Two threads reserving 5 of 5 units can both pass the check, and both reservations succeed (oversell). Because the write is an absolute value, a restock() committed between the read and the write is silently lost. The method also uses the shared connection outside the lock, so another thread's commit() or rollback() can land between its UPDATE and INSERT, committing a stock decrement with no reservation row or discarding half of it.", "fix": "Run the whole operation inside one locked transaction with a conditional relative update: UPDATE items SET stock = stock - ? WHERE id = ? AND stock >= ?. If rowcount is 0, raise KeyError when the item does not exist, otherwise return None. Then insert the reservation, invalidate the cache, commit (roll back on error), and log the event after commit, outside the lock."},
  {"title": "SQL injection in search_items", "location": "search_items", "severity": "critical", "explanation": "The fragment is put into the SQL with an f-string. search_items(\"x' UNION SELECT id, item_id, qty, created_at FROM reservations --\") reads other tables, and a plain apostrophe (\"O'Brien\") raises sqlite3.OperationalError.", "fix": "Pass the fragment as a bound parameter and never build SQL from input (see the LIKE finding for the matching expression)."},
  {"title": "Path traversal / arbitrary file write in export_csv", "location": "export_csv", "severity": "high", "explanation": "os.path.join(EXPORT_DIR, filename) accepts '../../home/svc/.bashrc', and for an absolute filename such as '/etc/cron.d/job' it drops EXPORT_DIR entirely. The service then overwrites any file it can write, and the content is partly attacker-controlled through item names. This also breaks the contract 'write to EXPORT_DIR/filename'.", "fix": "Accept only a single plain path component: a non-empty str, not '.' or '..', basename(filename) == filename, no altsep, no control or NUL characters. Otherwise raise ValueError."},
  {"title": "restock swallows every exception and returns None", "location": "restock", "severity": "high", "explanation": "The docstring promises ValueError for qty <= 0 and KeyError for an unknown item, but the blanket 'except Exception: return None' turns these, and any real database error, into a None return. Callers cannot tell success from failure, and errors are hidden.", "fix": "Remove the try/except. Validate qty (ValueError), raise KeyError when rowcount is 0 (rolling back), and return True on success."},
  {"title": "get_item cache is never invalidated and is filled without the lock (stale items and ETags)", "location": "get_item / update_price / restock / reserve / etag", "severity": "high", "explanation": "After get_item(id) caches an item, update_price, restock and reserve change the row but never clear the cache entry, so get_item keeps returning the old price and stock forever. etag() is computed from that stale dict, so a client keeps getting 304 Not Modified for outdated data. The cache is also checked and filled without the lock: a reader that selected the old row just before an update can store it after the update committed.", "fix": "Read and fill the cache under self.lock, and remove the item's cache entry inside the same locked transaction as every write to it (update_price, restock, reserve, insert)."},
  {"title": "get_item returns the shared cached dict", "location": "get_item", "severity": "medium", "explanation": "Every caller gets the same dict object (and the same tags list). A request handler that changes it, e.g. item['tags'].append('x') or item['price_cents'] = 0, silently corrupts what later get_item calls in every thread return.", "fix": "Return a copy that includes a new tags list: {**item, 'tags': list(item['tags'])}."},
  {"title": "Mutable default argument in add_item corrupts tags and mutates the caller's list", "location": "add_item (tags=[])", "severity": "high", "explanation": "tags.append('new') changes the single default list shared by all calls. The second item created without tags gets 'new,new', the third 'new,new,new', and so on. The list keeps growing across threads, and import_csv triggers this for every row. A list passed by the caller is also modified.", "fix": "Use tags=None, build a new list from the input, add 'new' once (skipping duplicates), and never modify the argument."},
  {"title": "list_items off-by-one: page 1 skips the first page; no bounds check", "location": "list_items", "severity": "high", "explanation": "OFFSET is page * per_page, so list_items(1) returns items 11-20 and the first page can never be reached, against 'page 1 is the first page'. page=0 silently acts as page 1, and per_page=-1 becomes LIMIT -1 (no limit), returning the whole table.", "fix": "Use OFFSET (page - 1) * per_page and raise ValueError unless page >= 1 and per_page >= 1 (both ints)."},
  {"title": "is_expired compares naive UTC with naive local time", "location": "reserve / is_expired", "severity": "high", "explanation": "reserve stores datetime.utcnow() (naive UTC) but is_expired subtracts it from datetime.now() (naive local time). On a UTC+2 server a new reservation looks 7200 s old and is expired at once; on UTC-5 it stays valid for 5 hours. utcnow() is also deprecated since Python 3.12.", "fix": "Store datetime.now(timezone.utc).isoformat(). In is_expired, parse the value, treat naive legacy values as UTC, and compare with datetime.now(timezone.utc)."},
  {"title": "order_total discount rounding is wrong", "location": "order_total", "severity": "medium", "explanation": "int(total - total*pct/100) truncates the discounted total, which rounds the discount up every time, and uses floats on money. Examples: 101 with SAVE10 gives 90 (should be 91), 101 with SAVE25 gives 75 (should be 76), 1 with SAVE10 gives 0 (should be 1). This breaks 'discount rounded to the nearest cent, halves rounding up'.", "fix": "Use integer arithmetic only: discount = (total * pct + 50) // 100; total -= discount."},
  {"title": "import_csv converts prices through float and truncates", "location": "import_csv", "severity": "medium", "explanation": "int(float(price) * 100) loses a cent on common prices: 0.29 becomes 28, 1.15 becomes 114, 4.35 becomes 434, 19.99 becomes 1998. 'nan' and 'inf' are not rejected.", "fix": "Parse with decimal.Decimal, reject non-finite values, and quantize price*100 to an integer with ROUND_HALF_UP; reject negative values."},
  {"title": "import_csv is not a CSV parser: export/import round-trip breaks, header ignored", "location": "import_csv", "severity": "medium", "explanation": "line.split(',') breaks on quoted fields. A name like 'Smith, J', which export_csv itself writes quoted, raises 'too many values to unpack', and so do embedded quotes or newlines. Blank lines crash. The header is skipped without checking, so reordered columns are read in the wrong order and a missing header silently drops the first data row. A UTF-8 BOM is not handled.", "fix": "Parse with csv.reader over io.StringIO(text, newline=''). Strip a BOM, skip blank rows, require the header to be exactly name,price,stock (any order) and map columns by name, check the field count per row, and report errors as ValueError with the line number."},
  {"title": "import_csv is not atomic", "location": "import_csv", "severity": "medium", "explanation": "Each row is committed separately through add_item. If row N is bad, rows 1..N-1 stay in the database and the caller gets an exception with no count, so retrying after fixing the file creates duplicates.", "fix": "Parse and validate every row first, insert them all in one transaction (roll back on any error), log the events after commit, and return the number inserted."},
  {"title": "Reads use the shared connection without the lock", "location": "list_items, search_items, is_expired, order_total, export_csv, get_item, add_order_line", "severity": "medium", "explanation": "All threads share one sqlite3 connection, and so one transaction state. Unlocked reads can see another thread's uncommitted writes (for example a half-finished reserve that is later rolled back). add_order_line checks that the item exists outside the lock that guards its insert.", "fix": "Do every database access, reads included, while holding self.lock, and do write-path checks inside the same transaction as the write."},
  {"title": "Negative, zero or non-integer quantities and prices are accepted", "location": "reserve, add_order_line, add_item, update_price, restock", "severity": "high", "explanation": "reserve(id, -5) passes the stock check and increases stock by 5, recording a negative reservation. add_order_line(order, id, -3) lowers or flips the order total. add_item and update_price accept negative or float prices and stocks, breaking 'all prices are integer cents' and putting data the CSV code cannot handle into the database.", "fix": "Check that values are ints (not bool) and in range: qty >= 1; price_cents and stock >= 0 and within SQLite's 64-bit range. Raise ValueError otherwise, which also covers restock's documented ValueError."},
  {"title": "Error paths leave the implicit transaction open", "location": "update_price, restock, add_item, add_order_line", "severity": "low", "explanation": "In legacy isolation mode the UPDATE opens a transaction even when it matches no rows. update_price and restock then raise KeyError without rolling back, and any exception after a write leaves it pending. Whichever thread commits or rolls back next on the shared connection finishes it for them.", "fix": "Wrap every write in one helper (lock, then commit on success, rollback on any exception, then release)."},
  {"title": "Default export directory in world-writable /tmp allows symlink and squatting attacks", "location": "export_csv", "severity": "medium", "explanation": "Another local user can create /tmp/inventory-exports first, either as a directory they own or as a symlink to one of the service's directories, or can plant out.csv as a symlink to a file of the service user. open(path, 'w') follows the link and overwrites the target; exports can also be read or tampered with.", "fix": "Create the directory with mode 0o700. Refuse it if the entry is owned by someone other than the service user or root, or if it is world-writable without the sticky bit. Write to a tempfile.mkstemp file in that directory (0600) and os.replace() it into place; os.replace does not follow a symlink at the destination."},
  {"title": "export_csv writes non-atomically, with the locale encoding and float formatting", "location": "export_csv", "severity": "low", "explanation": "Two concurrent exports to the same name truncate and interleave each other, and readers can see a half-written file. open() without encoding raises UnicodeEncodeError for names like 'café' under a C/POSIX locale. Prices are formatted via float division.", "fix": "Write a temporary file and os.replace() it, use encoding='utf-8', take the row snapshot under the lock, and format cents with integer divmod."},
  {"title": "CSV formula injection in exported files", "location": "export_csv", "severity": "low", "explanation": "A name such as '=HYPERLINK(\"http://evil\",\"x\")' or '@SUM(...)' is written as is and runs as a formula when staff open the export in a spreadsheet.", "fix": "Prefix names that start with = + - @ TAB or CR with a single quote, and have import_csv remove that prefix so the round trip still works."},
  {"title": "search_items uses LIKE semantics: wildcards and ASCII-only case folding", "location": "search_items", "severity": "medium", "explanation": "Even with a bound parameter, '%' and '_' in the fragment are LIKE wildcards ('_' matches every item). SQLite's LIKE only folds ASCII case, so 'ÉCLAIR' does not find 'éclair', which breaks 'name contains fragment (case-insensitive)'.", "fix": "Register a Python casefold SQL function on the connection and match with instr(py_casefold(name), ?) > 0, passing fragment.casefold() as the bound parameter."},
  {"title": "Foreign keys are declared but not enforced", "location": "__init__", "severity": "low", "explanation": "SQLite ignores REFERENCES unless PRAGMA foreign_keys is on for the connection, so order lines and reservations can point to items that do not exist.", "fix": "Run PRAGMA foreign_keys = ON right after connecting."},
  {"title": "reserve logs its audit event before the write", "location": "reserve", "severity": "low", "explanation": "The 'reserve' event is recorded before the UPDATE/INSERT, so a failed write still leaves an audit entry for a reservation that never happened. The sleep there also widens the race window.", "fix": "Log only after a successful commit, outside the lock, keeping the same event payload."},
  {"title": "Tags containing commas corrupt storage; 'new' can be duplicated", "location": "add_item / get_item", "severity": "low", "explanation": "Tags are stored comma-joined, so add_item(..., tags=['a,b']) comes back as ['a', 'b', 'new']. A caller passing ['new'] gets ['new', 'new']. A str argument would be split into single characters.", "fix": "Reject tags containing a comma and non-str tags (and a bare str argument), drop empty tags and duplicates, and add 'new' only if it is missing."}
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

import contextlib
import csv
import datetime
import decimal
import hashlib
import io
import os
import sqlite3
import stat
import tempfile
import threading
import time

EXPORT_DIR = os.environ.get("INVENTORY_EXPORT_DIR", "/tmp/inventory-exports")
RESERVATION_TTL_SECONDS = 60
COUPONS = {"SAVE10": 10, "SAVE25": 25}

_CSV_HEADER = ("name", "price", "stock")
_MAX_SQLITE_INT = 2**63 - 1
# Spreadsheet applications evaluate a cell that starts with one of these as a formula.
_FORMULA_CHARS = ("=", "+", "-", "@", "\t", "\r")


def _require_int(value, what: str, minimum: int) -> int:
    """Return value if it is an int in [minimum, 2**63 - 1]; otherwise raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an integer, got {value!r}")
    if not minimum <= value <= _MAX_SQLITE_INT:
        raise ValueError(f"{what} must be between {minimum} and {_MAX_SQLITE_INT}, got {value!r}")
    return value


def _casefold(value):
    return value.casefold() if isinstance(value, str) else value


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _format_cents(cents: int) -> str:
    """Integer cents -> dollars with exactly two decimals, without going through float."""
    sign = "-" if cents < 0 else ""
    dollars, rest = divmod(abs(cents), 100)
    return f"{sign}{dollars}.{rest:02d}"


def _parse_dollars(text: str) -> int:
    """Dollar amount such as "1.99" -> integer cents, exactly (sub-cent rounds half up)."""
    try:
        amount = decimal.Decimal(text.strip())
        if not amount.is_finite():
            raise decimal.InvalidOperation
        cents = (amount * 100).quantize(decimal.Decimal(1), rounding=decimal.ROUND_HALF_UP)
    except decimal.DecimalException:
        raise ValueError(f"invalid price {text!r}") from None
    return int(cents)


def _csv_escape(value: str) -> str:
    return "'" + value if value.startswith(_FORMULA_CHARS) else value


def _csv_unescape(value: str) -> str:
    if len(value) > 1 and value[0] == "'" and value[1] in _FORMULA_CHARS:
        return value[1:]
    return value


def _check_export_filename(filename) -> None:
    """Only a single plain file name is allowed, so the export stays inside EXPORT_DIR."""
    if (
        not isinstance(filename, str)
        or filename in ("", ".", "..")
        or os.path.basename(filename) != filename
        or (os.altsep is not None and os.altsep in filename)
        or any(ord(ch) < 32 or ch == "\x7f" for ch in filename)
    ):
        raise ValueError(f"invalid export filename {filename!r}")


def _check_export_dir(export_dir: str) -> None:
    """Refuse a directory that another local user could have planted or can tamper with."""
    entry = os.lstat(os.path.normpath(export_dir))
    target = os.stat(export_dir)
    if not stat.S_ISDIR(target.st_mode):
        raise NotADirectoryError(export_dir)
    if hasattr(os, "geteuid") and entry.st_uid not in (os.geteuid(), 0):
        raise PermissionError(f"export directory {export_dir!r} is owned by another user")
    if target.st_mode & stat.S_IWOTH and not target.st_mode & stat.S_ISVTX:
        raise PermissionError(f"export directory {export_dir!r} is world-writable")


class Inventory:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        # REFERENCES clauses are only enforced when foreign keys are switched on.
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.create_function("py_casefold", 1, _casefold)
        # Guards the shared connection (including its transaction state) and the item cache.
        # Every database access happens while holding it.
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

    @contextlib.contextmanager
    def _transaction(self):
        """Hold the lock for one write transaction: commit on success, roll back on error."""
        with self.lock:
            try:
                yield
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise

    def _log_event(self, kind: str, **data) -> None:
        # Durable audit write; the sleep stands in for the fsync latency of the real log.
        # Always called after the change is committed and without holding self.lock.
        self.events.append((kind, data))
        time.sleep(0.002)

    # -- items -------------------------------------------------------------------------------

    @staticmethod
    def _normalize_tags(tags) -> list[str]:
        if tags is None:
            tags = []
        elif isinstance(tags, str):
            raise TypeError("tags must be a list of strings, not a str")
        result: list[str] = []
        for tag in [*tags, "new"]:
            if not isinstance(tag, str):
                raise TypeError(f"tag must be a str, got {tag!r}")
            if "," in tag:
                raise ValueError(f"tag {tag!r} must not contain a comma")
            if tag and tag not in result:
                result.append(tag)
        return result

    def _insert_item(self, name: str, price_cents: int, stock: int, tags: list[str]) -> int:
        # Caller must be inside self._transaction().
        cur = self.db.execute(
            "INSERT INTO items (name, price_cents, stock, tags) VALUES (?, ?, ?, ?)",
            (name, price_cents, stock, ",".join(tags)),
        )
        self._cache.pop(cur.lastrowid, None)
        return cur.lastrowid

    def add_item(self, name: str, price_cents: int, stock: int, tags: list[str] | None = None) -> int:
        """Add an item and return its id. Every new item also gets the "new" tag."""
        if not isinstance(name, str):
            raise TypeError("name must be a str")
        _require_int(price_cents, "price_cents", 0)
        _require_int(stock, "stock", 0)
        tag_list = self._normalize_tags(tags)
        with self._transaction():
            item_id = self._insert_item(name, price_cents, stock, tag_list)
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
            # Hand out a copy so callers cannot mutate the shared cached entry.
            return {**item, "tags": list(item["tags"])}

    def etag(self, item_id: int) -> str:
        """HTTP ETag for an item's representation (a cache validator, not a secret)."""
        item = self.get_item(item_id)
        payload = f"{item['id']}:{item['name']}:{item['price_cents']}:{item['stock']}"
        return hashlib.md5(payload.encode()).hexdigest()

    def update_price(self, item_id: int, price_cents: int) -> None:
        """Set an item's price (integer cents >= 0). Raises KeyError for an unknown item."""
        _require_int(price_cents, "price_cents", 0)
        with self._transaction():
            cur = self.db.execute(
                "UPDATE items SET price_cents = ? WHERE id = ?", (price_cents, item_id)
            )
            if cur.rowcount == 0:
                raise KeyError(item_id)
            self._cache.pop(item_id, None)
        self._log_event("update_price", item_id=item_id, price_cents=price_cents)

    def list_items(self, page: int = 1, per_page: int = 10) -> list[dict]:
        """Items ordered by id; page 1 is the first page."""
        _require_int(page, "page", 1)
        _require_int(per_page, "per_page", 1)
        with self.lock:
            rows = self.db.execute(
                "SELECT id, name, price_cents, stock FROM items ORDER BY id LIMIT ? OFFSET ?",
                (per_page, (page - 1) * per_page),
            ).fetchall()
        return [dict(r) for r in rows]

    def search_items(self, fragment: str) -> list[dict]:
        """Items whose name contains fragment (case-insensitive)."""
        if not isinstance(fragment, str):
            raise TypeError("fragment must be a str")
        # Bound parameter (no SQL injection); instr() treats % and _ literally; casefold()
        # gives full Unicode case-insensitivity, unlike SQLite's ASCII-only LIKE.
        with self.lock:
            rows = self.db.execute(
                "SELECT id, name, price_cents, stock FROM items "
                "WHERE instr(py_casefold(name), ?) > 0 ORDER BY id",
                (fragment.casefold(),),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- stock -------------------------------------------------------------------------------

    def restock(self, item_id: int, qty: int) -> bool:
        """Add qty units. Raises ValueError for qty <= 0 and KeyError for an unknown item."""
        _require_int(qty, "qty", 1)
        with self._transaction():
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
        _require_int(qty, "qty", 1)
        with self._transaction():
            # Atomic check-and-decrement: never oversells and never loses a concurrent update.
            cur = self.db.execute(
                "UPDATE items SET stock = stock - ? WHERE id = ? AND stock >= ?",
                (qty, item_id, qty),
            )
            if cur.rowcount == 0:
                if self.db.execute("SELECT 1 FROM items WHERE id = ?", (item_id,)).fetchone() is None:
                    raise KeyError(item_id)
                return None
            cur = self.db.execute(
                "INSERT INTO reservations (item_id, qty, created_at) VALUES (?, ?, ?)",
                (item_id, qty, _utc_now().isoformat()),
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
        created = datetime.datetime.fromisoformat(row["created_at"])
        if created.tzinfo is None:
            # Rows written by older versions stored naive UTC timestamps.
            created = created.replace(tzinfo=datetime.timezone.utc)
        return (_utc_now() - created).total_seconds() > RESERVATION_TTL_SECONDS

    # -- orders ------------------------------------------------------------------------------

    def add_order_line(self, order_id: str, item_id: int, qty: int) -> None:
        """Add qty (>= 1) units of an item to an order. Raises KeyError for an unknown item."""
        _require_int(qty, "qty", 1)
        with self._transaction():
            if self.db.execute("SELECT 1 FROM items WHERE id = ?", (item_id,)).fetchone() is None:
                raise KeyError(item_id)
            self.db.execute(
                "INSERT INTO order_lines (order_id, item_id, qty) VALUES (?, ?, ?)",
                (order_id, item_id, qty),
            )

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
            # Exact integer arithmetic: round(total * pct / 100) with halves rounding up.
            total -= (total * pct + 50) // 100
        return total

    # -- CSV ---------------------------------------------------------------------------------

    def export_csv(self, filename: str) -> str:
        """Write all items to EXPORT_DIR/filename and return the path written."""
        export_dir = EXPORT_DIR
        _check_export_filename(filename)
        path = os.path.join(export_dir, filename)
        os.makedirs(export_dir, mode=0o700, exist_ok=True)
        _check_export_dir(export_dir)
        with self.lock:
            rows = self.db.execute(
                "SELECT name, price_cents, stock FROM items ORDER BY id"
            ).fetchall()
        # Write a private temp file and atomically rename it into place: readers never see a
        # partial file, concurrent exports cannot interleave, and a symlink planted at the
        # destination is replaced rather than followed.
        fd, tmp_path = tempfile.mkstemp(dir=export_dir, prefix=".export-", suffix=".tmp")
        try:
            try:
                f = os.fdopen(fd, "w", newline="", encoding="utf-8")
            except BaseException:
                os.close(fd)
                raise
            with f:
                writer = csv.writer(f)
                writer.writerow(_CSV_HEADER)
                for r in rows:
                    writer.writerow(
                        [_csv_escape(r["name"]), _format_cents(r["price_cents"]), r["stock"]]
                    )
            os.replace(tmp_path, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise
        return path

    def import_csv(self, text: str) -> int:
        """Import rows of a CSV with the header name,price,stock (price in dollars, e.g. 1.99).
        Returns the number of items added."""
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        if text.startswith("\ufeff"):  # UTF-8 BOM written by spreadsheet applications
            text = text[1:]
        reader = csv.reader(io.StringIO(text, newline=""))
        header: list[str] | None = None
        index: dict[str, int] = {}
        parsed: list[tuple[str, int, int]] = []
        try:
            for row in reader:
                if not any(field.strip() for field in row):
                    continue  # blank line
                if header is None:
                    header = [field.strip().lower() for field in row]
                    if sorted(header) != sorted(_CSV_HEADER):
                        raise ValueError(f"header must be name,price,stock, got {row!r}")
                    index = {col: header.index(col) for col in _CSV_HEADER}
                    continue
                if len(row) != len(header):
                    raise ValueError(f"expected {len(header)} fields, got {len(row)}")
                name = _csv_unescape(row[index["name"]])
                price_cents = _require_int(_parse_dollars(row[index["price"]]), "price", 0)
                stock = _require_int(int(row[index["stock"]].strip()), "stock", 0)
                parsed.append((name, price_cents, stock))
        except (ValueError, csv.Error) as exc:
            raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc

        # All-or-nothing: either every row is added or none is.
        tags = self._normalize_tags(None)
        with self._transaction():
            for name, price_cents, stock in parsed:
                self._insert_item(name, price_cents, stock, tags)
        for name, _, _ in parsed:
            self._log_event("add_item", name=name)
        return len(parsed)
```