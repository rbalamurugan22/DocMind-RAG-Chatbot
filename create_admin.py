"""
Create an admin account in the cloud database, from your own PC:

    .\\venv\\Scripts\\python.exe create_admin.py

It needs DATABASE_URL in a .env file next to this script (see .env.example).
This is the only way to create an admin.
"""

import getpass
import sys

import psycopg
from psycopg_pool import PoolTimeout

import accounts
from db import connection_settings, init_db, required


def main():
    settings = connection_settings(required("DATABASE_URL"))
    print(f"Database: {settings['host']}, project {settings['user'].rpartition('.')[2]}")
    try:
        psycopg.connect(**settings).close()  # a wrong password is reported at once
        init_db()
        username = input("Admin username: ")
        password = getpass.getpass("Password (hidden, min 8 characters): ")
        confirm = getpass.getpass("Confirm password: ")
        accounts.create_admin(username, password, confirm)
    except accounts.AccountError as e:
        sys.exit(f"Admin was not created: {e}")
    except (psycopg.OperationalError, PoolTimeout):
        sys.exit("The database cannot be reached or refused the login. Check DATABASE_URL in .env and your internet"
                 " connection. If both are fine, try again in a minute.")
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nCancelled.")
    print(f'Admin "{accounts.clean_username(username)}" created. You can log in now.')


if __name__ == "__main__":
    main()
