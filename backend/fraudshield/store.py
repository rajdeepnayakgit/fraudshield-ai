"""SQLite local preview or PostgreSQL with parameterized, session-scoped queries."""
import contextlib, os, sqlite3, json, time, threading
from pathlib import Path
class Store:
    def __init__(self,url=None):
        self.url=url or os.getenv('DATABASE_URL','')
        self.pg=self.url.startswith(('postgresql://','postgres://'))
        if self.url and not self.pg and not self.url.startswith('sqlite:///'):
            raise ValueError('Unsupported database URL')
        self.path=self.url[10:] if self.url.startswith('sqlite:///') else os.getenv('FRAUD_SQLITE_PATH','./fraudshield-local.sqlite3')
        if not self.pg: Path(self.path).parent.mkdir(parents=True,exist_ok=True)
        # Defer schema setup until the first successful connection. A transient
        # startup outage must not prevent the app from starting or retrying.
        self._initialized=False
        self._init_lock=threading.Lock()
    def _ensure_schema(self,c):
        if self._initialized:return
        with self._init_lock:
            if self._initialized:return
            self.execute(c,'''CREATE TABLE IF NOT EXISTS transactions (
            id TEXT PRIMARY KEY, session_id TEXT NOT NULL, created DOUBLE PRECISION NOT NULL, payload TEXT NOT NULL)''')
            self.execute(c,'CREATE INDEX IF NOT EXISTS tx_session_created ON transactions(session_id,created)')
            c.commit()
            self._initialized=True
    @contextlib.contextmanager
    def connect(self):
        if self.pg:
            import psycopg
            c=psycopg.connect(self.url,connect_timeout=5)
        else: c=sqlite3.connect(self.path,timeout=10)
        try:
            self._ensure_schema(c)
            yield c
            c.commit()
        except Exception:
            c.rollback(); raise
        finally: c.close()
    def ping(self):
        with self.connect() as c:
            # Verify the ledger is accessible; never read another session.
            self.execute(c,'SELECT 1 FROM transactions LIMIT 0')
            return self.execute(c,'SELECT 1').fetchone()[0]==1
    def execute(self,c,q,p=()):
        return c.execute(q.replace('?','%s') if self.pg else q,p)
    @property
    def mode(self): return 'PostgreSQL' if self.pg else 'SQLite preview'
    @property
    def event_order(self):
        # Every event has its own UTC ISO-8601 timestamp; created is the
        # insertion/retention time shared by a batch. Read persisted payloads
        # so previously saved batches are corrected without a migration.
        timestamp = "(payload::jsonb->>'timestamp')" if self.pg else "json_extract(payload, '$.timestamp')"
        return f"{timestamp} DESC, created DESC, id DESC"
    def add(self,session,rows):
        with self.connect() as c:
            now=time.time()
            self.execute(c,'DELETE FROM transactions WHERE created < ?', (now-86400,))
            for row in rows:
                self.execute(c,'INSERT INTO transactions (id,session_id,created,payload) VALUES (?,?,?,?)',(row['id'],session,now,json.dumps(row)))
            self.execute(c,f'DELETE FROM transactions WHERE session_id=? AND id NOT IN (SELECT id FROM transactions WHERE session_id=? ORDER BY {self.event_order} LIMIT 500)',(session,session))
            self.execute(c,f'DELETE FROM transactions WHERE id NOT IN (SELECT id FROM transactions ORDER BY {self.event_order} LIMIT 10000)')
    def rows(self,session):
        with self.connect() as c:
            return [json.loads(row[0]) for row in self.execute(c,f'SELECT payload FROM transactions WHERE session_id=? AND created>=? ORDER BY {self.event_order} LIMIT 500',(session,time.time()-86400)).fetchall()]
    def reset(self,session):
        with self.connect() as c: self.execute(c,'DELETE FROM transactions WHERE session_id=?',(session,))
