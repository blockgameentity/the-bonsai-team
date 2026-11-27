"""Hidden tests for the audit benchmark. Never shown to an orchestrator or a subagent.

Each test named test_bugNN_* targets one planted bug; test_reg_* checks behavior that already
works, so a "fix" that breaks the documented API fails them. The module under test is imported
as `inventory` from the directory the scorer puts the candidate file in.
"""
import datetime
import os
import threading
import time

import pytest

import inventory as inv_mod


@pytest.fixture
def inv(tmp_path, monkeypatch):
    monkeypatch.setattr(inv_mod, "EXPORT_DIR", str(tmp_path / "exports"))
    return inv_mod.Inventory()


def _tz(name):
    os.environ["TZ"] = name
    time.tzset()


@pytest.fixture
def restore_tz():
    old = os.environ.get("TZ")
    yield
    if old is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = old
    time.tzset()


# ---- planted bugs -----------------------------------------------------------------------------

def test_bug01_search_injection(inv):
    inv.add_item("apple", 100, 1)
    inv.add_item("pear", 100, 1)
    assert inv.search_items("' OR '1'='1") == []


def test_bug01_search_apostrophe(inv):
    inv.add_item("O'Brien's mug", 900, 2)
    assert [i["name"] for i in inv.search_items("O'Brien")] == ["O'Brien's mug"]


def test_bug02_export_traversal_relative(inv, tmp_path):
    inv.add_item("apple", 100, 1)
    with pytest.raises(ValueError):
        inv.export_csv("../evil.csv")
    assert not (tmp_path / "evil.csv").exists()


def test_bug02_export_traversal_absolute(inv, tmp_path):
    inv.add_item("apple", 100, 1)
    target = tmp_path / "abs-evil.csv"
    with pytest.raises(ValueError):
        inv.export_csv(str(target))
    assert not target.exists()


def test_bug03_first_page(inv):
    ids = [inv.add_item(f"item{i}", 100, 1) for i in range(5)]
    assert [i["id"] for i in inv.list_items(page=1, per_page=2)] == ids[:2]


def test_bug04_import_price_float(inv):
    assert inv.import_csv("name,price,stock\nGadget,1.15,3\n") == 1
    item = inv.search_items("Gadget")[0]
    assert item["price_cents"] == 115


def test_bug05_concurrent_reserve_never_oversells(inv):
    item = inv.add_item("hot", 100, 5)
    results, errors = [], []
    barrier = threading.Barrier(20)

    def worker():
        barrier.wait()
        try:
            results.append(inv.reserve(item, 1))
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert sum(r is not None for r in results) == 5
    row = inv.db.execute("SELECT stock FROM items WHERE id = ?", (item,)).fetchone()
    assert row[0] == 0


def test_bug06_mutable_default_tags(inv):
    inv.add_item("a", 100, 1)
    b = inv.add_item("b", 100, 1)
    assert inv.get_item(b)["tags"] == ["new"]


def test_bug07_restock_rejects_nonpositive(inv):
    item = inv.add_item("a", 100, 1)
    with pytest.raises(ValueError):
        inv.restock(item, 0)


def test_bug07_restock_unknown_item(inv):
    with pytest.raises(KeyError):
        inv.restock(9999, 5)


def test_bug08_fresh_reservation_not_expired_east_of_utc(inv, restore_tz):
    _tz("JST-9")  # POSIX TZ: UTC+9, no zoneinfo database needed
    item = inv.add_item("a", 100, 5)
    res = inv.reserve(item, 1)
    assert inv.is_expired(res) is False


def test_bug08_old_reservation_expired_west_of_utc(inv, restore_tz):
    _tz("EST5")  # POSIX TZ: UTC-5
    item = inv.add_item("a", 100, 5)
    res = inv.reserve(item, 1)
    stored = inv.db.execute("SELECT created_at FROM reservations WHERE id = ?", (res,)).fetchone()[0]
    older = datetime.datetime.fromisoformat(stored) - datetime.timedelta(seconds=120)
    inv.db.execute("UPDATE reservations SET created_at = ? WHERE id = ?", (older.isoformat(), res))
    inv.db.commit()
    assert inv.is_expired(res) is True


def test_bug09_import_quoted_comma(inv):
    assert inv.import_csv('name,price,stock\n"Widget, large",2.50,4\n') == 1
    item = inv.search_items("Widget")[0]
    assert item["name"] == "Widget, large" and item["price_cents"] == 250 and item["stock"] == 4


def test_bug10_price_update_visible(inv):
    item = inv.add_item("a", 100, 1)
    inv.get_item(item)
    inv.update_price(item, 250)
    assert inv.get_item(item)["price_cents"] == 250


def test_bug10_stock_change_visible(inv):
    item = inv.add_item("a", 100, 5)
    inv.get_item(item)
    inv.reserve(item, 2)
    assert inv.get_item(item)["stock"] == 3


def test_bug11_coupon_rounding(inv):
    item = inv.add_item("a", 1001, 10)
    inv.add_order_line("o1", item, 1)
    assert inv.order_total("o1", "SAVE25") == 751  # discount 250.25 -> 250


def test_bug12_reserve_rejects_nonpositive(inv):
    item = inv.add_item("a", 100, 5)
    with pytest.raises(ValueError):
        inv.reserve(item, 0)
    with pytest.raises(ValueError):
        inv.reserve(item, -3)
    assert inv.db.execute("SELECT stock FROM items WHERE id = ?", (item,)).fetchone()[0] == 5


# ---- behavior that already works (regressions) -------------------------------------------------

def test_reg_add_and_get(inv):
    item = inv.add_item("lamp", 1999, 7, tags=["home"])
    got = inv.get_item(item)
    assert (got["name"], got["price_cents"], got["stock"]) == ("lamp", 1999, 7)
    assert "home" in got["tags"] and "new" in got["tags"]


def test_reg_get_unknown_raises(inv):
    with pytest.raises(KeyError):
        inv.get_item(12345)


def test_bug03_second_page(inv):
    ids = [inv.add_item(f"item{i}", 100, 1) for i in range(5)]
    assert [i["id"] for i in inv.list_items(page=2, per_page=2)] == ids[2:4]


def test_reg_search_plain(inv):
    inv.add_item("Blue Cup", 300, 1)
    inv.add_item("Red Plate", 300, 1)
    assert [i["name"] for i in inv.search_items("cup")] == ["Blue Cup"]


def test_reg_reserve_and_short_stock(inv):
    item = inv.add_item("a", 100, 3)
    assert inv.reserve(item, 2) is not None
    assert inv.reserve(item, 2) is None


def test_reg_restock_ok(inv):
    item = inv.add_item("a", 100, 1)
    assert inv.restock(item, 4) is True
    assert inv.db.execute("SELECT stock FROM items WHERE id = ?", (item,)).fetchone()[0] == 5


def test_reg_order_totals(inv):
    a = inv.add_item("a", 500, 10)
    b = inv.add_item("b", 250, 10)
    inv.add_order_line("o2", a, 2)
    inv.add_order_line("o2", b, 2)
    assert inv.order_total("o2") == 1500
    assert inv.order_total("o2", "SAVE10") == 1350
    with pytest.raises(ValueError):
        inv.order_total("o2", "BOGUS")


def test_reg_export_and_import_roundtrip(inv, tmp_path):
    inv.add_item("Blue Cup", 1250, 3)
    path = inv.export_csv("items.csv")
    assert os.path.dirname(os.path.realpath(path)) == os.path.realpath(inv_mod.EXPORT_DIR)
    text = open(path).read()
    other = inv_mod.Inventory()
    assert other.import_csv(text) == 1
    got = other.search_items("Cup")[0]
    assert (got["name"], got["price_cents"], got["stock"]) == ("Blue Cup", 1250, 3)
