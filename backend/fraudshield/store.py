"""SQLite local preview or PostgreSQL with parameterized, session-scoped queries."""
import contextlib, os, sqlite3, json, time, threading, uuid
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
            self.execute(c,'''CREATE TABLE IF NOT EXISTS real_replay_state (
            session_id TEXT PRIMARY KEY, cursor INTEGER NOT NULL, touched DOUBLE PRECISION NOT NULL)''')
            self.execute(c,'''CREATE TABLE IF NOT EXISTS real_transactions (
            id TEXT PRIMARY KEY, session_id TEXT NOT NULL, seq INTEGER NOT NULL,
            created DOUBLE PRECISION NOT NULL, payload TEXT NOT NULL)''')
            self.execute(c,'CREATE INDEX IF NOT EXISTS real_tx_session_seq ON real_transactions(session_id,seq)')
            self.execute(c,'CREATE INDEX IF NOT EXISTS real_tx_created ON real_transactions(created)')
            self.execute(c,'''CREATE TABLE IF NOT EXISTS real_requests (
            id TEXT PRIMARY KEY, session_id TEXT NOT NULL, created DOUBLE PRECISION NOT NULL,
            status INTEGER NOT NULL, latency_ms DOUBLE PRECISION NOT NULL)''')
            self.execute(c,'CREATE INDEX IF NOT EXISTS real_req_session_created ON real_requests(session_id,created)')
            self.execute(c,'CREATE INDEX IF NOT EXISTS real_req_created ON real_requests(created)')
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

    # Separate, bounded real-data replay ledger and cursor. The session token
    # remains the private key, never a public field in responses.
    def _lock_replay(self,c,session,now):
        if not self.pg: self.execute(c,'BEGIN IMMEDIATE')
        inserted=self.execute(c,'INSERT INTO real_replay_state(session_id,cursor,touched) VALUES (?,0,?) ON CONFLICT (session_id) DO NOTHING',(session,now))
        # Ledger reads and failed requests can precede the first successful
        # replay. Their five-minute window is independent of cursor lifetime.
        # Only an explicit reset clears current request measurements.
        if inserted.rowcount==1:
            self.execute(c,'DELETE FROM real_transactions WHERE session_id=?',(session,))
        lock=' FOR UPDATE' if self.pg else ''
        cursor,touched=self.execute(c,'SELECT cursor,touched FROM real_replay_state WHERE session_id=?'+lock,(session,)).fetchone()
        if touched<now-86400:
            self.execute(c,'DELETE FROM real_transactions WHERE session_id=?',(session,))
            cursor=0
            self.execute(c,'UPDATE real_replay_state SET cursor=0,touched=? WHERE session_id=?',(now,session))
        return int(cursor)
    def real_replay(self,session,count,total,score):
        now=time.time()
        with self.connect() as c:
            cursor=self._lock_replay(c,session,now)
            end=min(total,cursor+count)
            rows=score(cursor,end) if end>cursor else []
            if len(rows)!=max(0,end-cursor): raise RuntimeError('Incomplete replay batch')
            for sequence,row in enumerate(rows,start=cursor):
                self.execute(c,'INSERT INTO real_transactions(id,session_id,seq,created,payload) VALUES (?,?,?,?,?)',
                             (row['id'],session,sequence,now,json.dumps(row,allow_nan=False)))
            self.execute(c,'UPDATE real_replay_state SET cursor=?,touched=? WHERE session_id=?',(max(cursor,end),now,session))
            self.execute(c,'DELETE FROM real_transactions WHERE created < ?',(now-86400,))
            self.execute(c,'DELETE FROM real_transactions WHERE session_id=? AND id NOT IN (SELECT id FROM real_transactions WHERE session_id=? ORDER BY seq DESC LIMIT 500)',(session,session))
            self.execute(c,'DELETE FROM real_transactions WHERE id NOT IN (SELECT id FROM real_transactions ORDER BY created DESC,id DESC LIMIT 10000)')
            self.execute(c,'DELETE FROM real_replay_state WHERE touched < ?',(now-86400,))
            self.execute(c,'DELETE FROM real_replay_state WHERE session_id NOT IN (SELECT session_id FROM real_replay_state ORDER BY touched DESC,session_id DESC LIMIT 1000)')
            return rows
    def _real_rows(self,c,session,now):
        return [json.loads(r[0]) for r in self.execute(c,'SELECT t.payload FROM real_transactions t INNER JOIN real_replay_state s ON t.session_id=s.session_id WHERE t.session_id=? AND t.created>=? AND s.touched>=? ORDER BY t.seq DESC LIMIT 500',(session,now-86400,now-86400)).fetchall()]
    def real_rows(self,session):
        with self.connect() as c: return self._real_rows(c,session,time.time())
    def real_reset(self,session):
        now=time.time()
        with self.connect() as c:
            self._lock_replay(c,session,now)
            self.execute(c,'DELETE FROM real_transactions WHERE session_id=?',(session,))
            self.execute(c,'DELETE FROM real_requests WHERE session_id=?',(session,))
            self.execute(c,'UPDATE real_replay_state SET cursor=0,touched=? WHERE session_id=?',(now,session))
    def real_record_request(self,session,status,latency_ms):
        now=time.time()
        with self.connect() as c:
            self.execute(c,'INSERT INTO real_requests(id,session_id,created,status,latency_ms) VALUES (?,?,?,?,?)',(uuid.uuid4().hex,session,now,int(status),float(latency_ms)))
            self.execute(c,'DELETE FROM real_requests WHERE created < ?',(now-300,))
            self.execute(c,'DELETE FROM real_requests WHERE session_id=? AND id NOT IN (SELECT id FROM real_requests WHERE session_id=? ORDER BY created DESC,id DESC LIMIT 300)',(session,session))
            self.execute(c,'DELETE FROM real_requests WHERE id NOT IN (SELECT id FROM real_requests ORDER BY created DESC,id DESC LIMIT 5000)')
    def real_snapshot(self,session,window_seconds=300):
        now=time.time()
        with self.connect() as c:
            # Read all three components in one database snapshot. Separate
            # SELECTs at SQLite autocommit or PostgreSQL READ COMMITTED can
            # mix a pre-replay cursor with post-replay rows/telemetry.
            self.execute(c,'SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY' if self.pg else 'BEGIN')
            state=self.execute(c,'SELECT cursor FROM real_replay_state WHERE session_id=? AND touched>=?',(session,now-86400)).fetchone()
            rows=self._real_rows(c,session,now)
            reqs=[dict(status=int(row[0]),latency_ms=float(row[1])) for row in self.execute(c,'SELECT status,latency_ms FROM real_requests WHERE session_id=? AND created>=? ORDER BY created DESC,id DESC LIMIT 300',(session,now-window_seconds)).fetchall()]
            return int(state[0]) if state else 0,rows,reqs
