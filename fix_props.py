# Fix calibrate.py
content = open('statscout/engine/calibrate.py').read()
old1 = '''    rows = db.execute(
        "SELECT model_prob, result FROM picks WHERE result IS NOT NULL AND prop = 0"
    ).fetchall()'''
new1 = '''    rows = db.execute(
        "SELECT model_prob, result FROM picks WHERE result IS NOT NULL"
    ).fetchall()'''
assert old1 in content, 'calibrate calibrate pattern not found'
content = content.replace(old1, new1)

old2 = '''        "SELECT id, event_id, market, outcome FROM picks WHERE result IS NULL AND prop = 0"
    ).fetchall()'''
new2 = '''        "SELECT id, event_id, market, outcome FROM picks WHERE result IS NULL"
    ).fetchall()'''
assert old2 in content, 'calibrate grade pattern not found'
content = content.replace(old2, new2)
open('statscout/engine/calibrate.py', 'w').write(content)
print('calibrate.py fixed')

# Fix main.py CLV backfill
content = open('statscout/main.py').read()
old3 = '''    for p in db.execute("SELECT id, event_id, market, outcome, entry_price, entry_point, clv_delta FROM picks WHERE clv_delta IS NULL AND result IS NULL"):'''
assert old3 in content, 'main.py CLV pattern not found'
print('main.py CLV already clean')
open('statscout/main.py', 'w').write(content)
