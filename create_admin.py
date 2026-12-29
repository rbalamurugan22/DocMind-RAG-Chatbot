"""
Create an admin account. Run it in a terminal:

    .\\venv\\Scripts\\python.exe create_admin.py

This is the only way to create an admin. Documents from the single-user version
of the app are given to the first admin.
"""

import getpass
import sys

import accounts


def main():
    first = not accounts.has_admin()
    try:
        username = input("Admin username: ")
        password = getpass.getpass("Password (hidden, min 8 characters): ")
        confirm = getpass.getpass("Confirm password: ")
        accounts.create_admin(username, password, confirm)
    except accounts.AccountError as e:
        sys.exit(f"Admin was not created: {e}")
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nCancelled.")
    print(f'Admin "{accounts.clean_username(username)}" created. You can log in now.')
    if first:
        print("Documents that were already in chroma_db now belong to this admin.")


if __name__ == "__main__":
    main()
