"""Accounts, child sessions, and handwriting progress for Doodlebud."""
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
from pathlib import Path
import secrets
import sqlite3
from threading import Lock
import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api")
COOKIE = "doodlebud_session"
PARENT_ACCESS_AGE = 10 * 60
SESSION_AGE = 12 * 60 * 60
DATABASE = Path(os.environ.get("DOODLEBUD_DB", Path(__file__).with_name("doodlebud.sqlite3")))
failures = {}
failure_lock = Lock()


@contextmanager
def database():
    db = sqlite3.connect(DATABASE)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        with db:
            yield db
    finally:
        db.close()


def init_database():
    with database() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS accounts (
                id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, secret TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS children (
                id INTEGER PRIMARY KEY, account_id INTEGER NOT NULL REFERENCES accounts(id),
                name TEXT NOT NULL, code TEXT UNIQUE NOT NULL, secret TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY, account_id INTEGER REFERENCES accounts(id),
                child_id INTEGER REFERENCES children(id), expires INTEGER NOT NULL,
                CHECK ((account_id IS NULL) <> (child_id IS NULL))
            );
            CREATE TABLE IF NOT EXISTS parent_access (
                token TEXT PRIMARY KEY,
                session_token TEXT UNIQUE NOT NULL REFERENCES sessions(token) ON DELETE CASCADE,
                expires INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY, child_id INTEGER NOT NULL REFERENCES children(id),
                letter TEXT NOT NULL, outcome TEXT NOT NULL,
                created INTEGER NOT NULL, recovered INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS attempts_child_letter ON attempts(child_id, letter, id);
            CREATE INDEX IF NOT EXISTS attempts_child_date ON attempts(child_id, created);
        """)
        db.execute("BEGIN IMMEDIATE")
        columns = {row["name"] for row in db.execute("PRAGMA table_info(accounts)")}
        if "parent_pin" not in columns:
            db.execute("ALTER TABLE accounts ADD COLUMN parent_pin TEXT")
            db.execute("DELETE FROM parent_access")
        attempt_columns = {row["name"] for row in db.execute("PRAGMA table_info(attempts)")}
        if "activity" not in attempt_columns:
            db.execute("ALTER TABLE attempts ADD COLUMN activity TEXT NOT NULL DEFAULT 'practice' CHECK (activity IN ('practice', 'quiz'))")


class AdultLogin(BaseModel):
    username: str = Field(min_length=3, max_length=40, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=128)


class ChildProfile(BaseModel):
    name: str = Field(min_length=1, max_length=30)


class ParentUnlock(BaseModel):
    pin: str = Field(pattern=r"^[0-9]{4,6}$")


class AccountRegistration(AdultLogin, ParentUnlock):
    pass


class ParentPinSetup(ParentUnlock):
    password: str = Field(min_length=8, max_length=128)


def secret_hash(secret, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", secret.encode(), bytes.fromhex(salt), 600_000)
    return f"{salt}:{digest.hex()}"


def session_digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def current_session(request):
    token = request.cookies.get(COOKIE)
    if not token:
        return None
    with database() as db:
        return db.execute(
            """SELECT s.token, s.account_id, a.username, a.parent_pin IS NOT NULL AS pin_set
               FROM sessions s JOIN accounts a ON a.id = s.account_id
               WHERE s.token = ? AND s.expires > ?""",
            (session_digest(token), int(time.time())),
        ).fetchone()


def require_account(request):
    session = current_session(request)
    if session is None:
        raise HTTPException(401, "Please sign in again.")
    return session


def require_parent(request):
    account = require_account(request)
    grant = request.headers.get("X-Parent-Access")
    if grant:
        with database() as db:
            row = db.execute(
                "SELECT 1 FROM parent_access WHERE token = ? AND session_token = ? AND expires > ?",
                (session_digest(grant), account["token"], int(time.time())),
            ).fetchone()
        if row:
            return account
    raise HTTPException(403, "Unlock the parent dashboard with your PIN.")


def require_child_profile(request, profile_id):
    account = require_account(request)
    with database() as db:
        row = db.execute("SELECT id FROM children WHERE id = ? AND account_id = ?",
                         (profile_id, account["account_id"])).fetchone()
    if row is None:
        raise HTTPException(404, "Choose a child profile from this account.")
    return row["id"]


def set_session(request, response, *, account_id):
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    with database() as db:
        db.execute("DELETE FROM sessions WHERE expires <= ?", (now,))
        previous = request.cookies.get(COOKIE)
        if previous:
            db.execute("DELETE FROM sessions WHERE token = ?", (session_digest(previous),))
        db.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)",
                   (session_digest(token), account_id, None, now + SESSION_AGE))
    response.set_cookie(COOKIE, token, max_age=SESSION_AGE, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https")
    return token


def authenticate(request, identity, password, row, error):
    ip = request.client.host if request.client else "local"
    now = time.monotonic()
    keys = [(ip, "*"), (ip, identity)]
    with failure_lock:
        for key in list(failures):
            queue = failures[key]
            while queue and now - queue[0] > 300:
                queue.popleft()
            if not queue:
                del failures[key]
        if any(len(failures.get(key, ())) >= limit for key, limit in zip(keys, (25, 6))):
            raise HTTPException(429, "Too many tries. Please wait a few minutes.")
        for key in keys:
            failures.setdefault(key, deque()).append(now)
    expected = row["secret"] if row else "0" * 32 + ":" + "0" * 64
    valid = hmac.compare_digest(secret_hash(password, expected.split(":")[0]), expected)
    if row is None or not valid:
        raise HTTPException(401, error)
    with failure_lock:
        for key in keys:
            queue = failures.get(key)
            if queue and now in queue:
                queue.remove(now)


@router.post("/register", status_code=201)
def register(body: AccountRegistration, request: Request, response: Response):
    username = body.username.lower()
    try:
        with database() as db:
            account_id = db.execute("INSERT INTO accounts(username, secret, parent_pin) VALUES (?, ?, ?)",
                                    (username, secret_hash(body.password), secret_hash(body.pin))).lastrowid
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, "That username is already taken.") from exc
    token = set_session(request, response, account_id=account_id)
    # The PIN was just chosen, so open the parent dashboard straight away.
    grant = secrets.token_urlsafe(32)
    with database() as db:
        db.execute("INSERT INTO parent_access VALUES (?, ?, ?)",
                   (session_digest(grant), session_digest(token), int(time.time()) + PARENT_ACCESS_AGE))
    response.headers["Cache-Control"] = "no-store"
    return {"role": "adult", "name": username, "pin_set": True,
            "grant": grant, "expires_in": PARENT_ACCESS_AGE}


@router.post("/adult-login")
def adult_login(body: AdultLogin, request: Request, response: Response):
    username = body.username.lower()
    with database() as db:
        row = db.execute("SELECT * FROM accounts WHERE username = ?", (username,)).fetchone()
    authenticate(request, f"adult:{username}", body.password, row, "Username or password is incorrect.")
    set_session(request, response, account_id=row["id"])
    return {"role": "adult", "name": username, "pin_set": row["parent_pin"] is not None}


@router.post("/parent-pin", status_code=204)
def parent_pin_setup(body: ParentPinSetup, request: Request):
    account = require_account(request)
    with database() as db:
        row = db.execute("SELECT secret FROM accounts WHERE id = ?", (account["account_id"],)).fetchone()
    authenticate(request, f"adult:{account['username']}", body.password, row, "That account password didn’t match.")
    pin_hash = secret_hash(body.pin)
    with database() as db:
        updated = db.execute("UPDATE accounts SET parent_pin = ? WHERE id = ? AND parent_pin IS NULL",
                             (pin_hash, account["account_id"]))
        if not updated.rowcount:
            raise HTTPException(409, "This account already has a parent PIN.")


@router.post("/parent-unlock")
def parent_unlock(body: ParentUnlock, request: Request, response: Response):
    account = require_account(request)
    if not account["pin_set"]:
        raise HTTPException(409, "Set up your parent PIN first.")
    with database() as db:
        row = db.execute("SELECT parent_pin AS secret FROM accounts WHERE id = ?", (account["account_id"],)).fetchone()
    authenticate(request, f"parent-pin:{account['username']}", body.pin, row, "That parent PIN didn’t match.")
    grant = secrets.token_urlsafe(32)
    with database() as db:
        db.execute("DELETE FROM parent_access WHERE session_token = ?", (account["token"],))
        db.execute("INSERT INTO parent_access VALUES (?, ?, ?)",
                   (session_digest(grant), account["token"], int(time.time()) + PARENT_ACCESS_AGE))
    response.headers["Cache-Control"] = "no-store"
    return {"grant": grant, "expires_in": PARENT_ACCESS_AGE}


@router.post("/parent-lock", status_code=204)
def parent_lock(request: Request):
    account = require_account(request)
    grant = request.headers.get("X-Parent-Access")
    if grant:
        with database() as db:
            db.execute("DELETE FROM parent_access WHERE session_token = ? AND token = ?",
                       (account["token"], session_digest(grant)))


@router.get("/session")
def session(request: Request):
    row = current_session(request)
    if row is None:
        return {"role": None}
    return {"role": "adult", "name": row["username"], "pin_set": bool(row["pin_set"])}


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response):
    token = request.cookies.get(COOKIE)
    if token:
        with database() as db:
            db.execute("DELETE FROM sessions WHERE token = ?", (session_digest(token),))
    response.delete_cookie(COOKIE)


@router.get("/children")
def children(request: Request):
    adult = require_account(request)
    with database() as db:
        return [dict(row) for row in db.execute(
            "SELECT id, name FROM children WHERE account_id = ? ORDER BY id",
            (adult["account_id"],),
        )]


@router.post("/children", status_code=201)
def create_child(body: ChildProfile, request: Request):
    adult = require_parent(request)
    name = body.name.strip()
    if not name:
        raise HTTPException(422, "Enter a name for the child profile.")
    # Keep legacy columns for existing databases; child PIN sign-in has been retired.
    secret = secrets.token_hex(32)
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    with database() as db:
        while True:
            code = "".join(secrets.choice(alphabet) for _ in range(6))
            cursor = db.execute(
                "INSERT OR IGNORE INTO children(account_id, name, code, secret) VALUES (?, ?, ?, ?)",
                (adult["account_id"], name, code, secret),
            )
            if cursor.rowcount:
                return {"id": cursor.lastrowid, "name": name}


def record_attempt(child_id, letter, outcome, activity="practice"):
    with database() as db:
        # Lock before reading the last result so simultaneous checks have a consistent order.
        db.execute("BEGIN IMMEDIATE")
        last = db.execute(
            "SELECT outcome FROM attempts WHERE child_id = ? AND letter = ? ORDER BY id DESC LIMIT 1",
            (child_id, letter),
        ).fetchone()
        recovered = bool(outcome == "match" and last and last["outcome"] != "match")
        db.execute("INSERT INTO attempts(child_id, letter, outcome, created, recovered, activity) VALUES (?, ?, ?, ?, ?, ?)",
                   (child_id, letter, outcome, int(time.time()), recovered, activity))


@router.get("/children/{child_id}/practice-summary")
def practice_summary(child_id: int, request: Request):
    child_id = require_child_profile(request, child_id)
    with database() as db:
        rows = db.execute(
            """SELECT letter, COUNT(*) AS tries, SUM(outcome = 'match') AS matches
               FROM attempts WHERE child_id = ? GROUP BY letter""",
            (child_id,),
        ).fetchall()
    return {row["letter"]: {"tries": row["tries"], "matches": row["matches"]} for row in rows}


@router.get("/children/{child_id}/progress")
def progress(child_id: int, request: Request, tz: str = "UTC"):
    adult = require_parent(request)
    try:
        zone = ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError):
        zone = timezone.utc
    today = datetime.now(zone).date()
    first_day = today - timedelta(days=6)
    chart = {str(first_day + timedelta(days=i)): {"total": 0, "matched": 0} for i in range(7)}

    with database() as db:
        child = db.execute("SELECT id FROM children WHERE id = ? AND account_id = ?",
                           (child_id, adult["account_id"])).fetchone()
        if child is None:
            raise HTTPException(404, "Child profile not found.")
        totals = db.execute(
            """SELECT letter, COUNT(*) AS total, SUM(outcome = 'match') AS matched,
               SUM(outcome = 'try_again') AS retry, SUM(outcome = 'unsure') AS unsure
               FROM attempts WHERE child_id = ? GROUP BY letter""", (child_id,),
        ).fetchall()
        start = int(datetime.combine(first_day, datetime.min.time(), zone).timestamp())
        for row in db.execute("SELECT created, outcome FROM attempts WHERE child_id = ? AND created >= ?",
                              (child_id, start)):
            day = str(datetime.fromtimestamp(row["created"], zone).date())
            if day in chart:
                chart[day]["total"] += 1
                chart[day]["matched"] += row["outcome"] == "match"
        kept_going = db.execute("SELECT 1 FROM attempts WHERE child_id = ? AND recovered = 1 LIMIT 1",
                                (child_id,)).fetchone() is not None

    letters = {row["letter"]: dict(row) for row in totals}
    difficult = sorted((row for row in letters.values() if row["total"] >= 3 and row["matched"] < row["total"]),
                       key=lambda row: (-(row["total"] - row["matched"]) / row["total"], -row["total"], row["letter"]))
    return {
        "letters": letters,
        "difficult": difficult[:3],
        "days": [{"date": day, **counts} for day, counts in chart.items()],
        "badges": {"first": bool(letters), "star": any(row["matched"] >= 3 for row in totals),
                   "explorer": len(letters) >= 5, "again": kept_going},
    }
