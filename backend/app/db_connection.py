import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# Find the project root: E:\Bluefin
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Explicitly load the project's .env file
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE, override=True)

# Read database configuration
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")

# Diagnostic information (password is never displayed)
print("Environment file found:", ENV_FILE.exists())
print("Database host:", repr(DB_HOST))
print("Database port:", repr(DB_PORT))
print("Database name:", repr(DB_NAME))
print("Database user:", repr(DB_USER))
print("Password loaded:", DB_PASSWORD is not None)
print("Password contains @:", "@" in DB_PASSWORD if DB_PASSWORD else False)

# Safely create database URL
database_url = URL.create(
    drivername="postgresql+psycopg",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST or "localhost",
    port=int(DB_PORT or 5432),
    database=DB_NAME or "bluefin_db"
)

engine = create_engine(database_url, pool_pre_ping=True)


def test_connection():
    try:
        with engine.connect() as connection:
            result = connection.execute(text("SELECT current_database()"))
            print("\nBluefin database connected successfully!")
            print("Database:", result.scalar())

    except Exception as error:
        print("\nConnection failed:", error)


if __name__ == "__main__":
    test_connection()