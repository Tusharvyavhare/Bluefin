
from fastapi import Depends
from backend.app.dependencies import get_current_user
from fastapi import APIRouter, HTTPException, status
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from backend.app.db_connection import engine
from backend.app.schemas import UserRegister, UserLogin
from backend.app.security import (
    hash_password,
    verify_password,
    create_access_token
)

router = APIRouter(
    prefix="/api/v1/auth",
    tags=["Authentication"]
)


# USER REGISTRATION
@router.post("/register", status_code=status.HTTP_201_CREATED)
def register_user(user: UserRegister):

    email = str(user.email).strip().lower()
    full_name = user.full_name.strip()

    if not full_name:
        raise HTTPException(
            status_code=400,
            detail="Full name cannot be empty"
        )

    try:
        with engine.begin() as connection:

            existing_user = connection.execute(
                text("""
                    SELECT id
                    FROM users
                    WHERE LOWER(email) = :email
                """),
                {"email": email}
            ).fetchone()

            if existing_user:
                raise HTTPException(
                    status_code=409,
                    detail="Email already registered"
                )

            result = connection.execute(
                text("""
                    INSERT INTO users
                    (full_name, email, password_hash, role, is_active)
                    VALUES
                    (:full_name, :email, :password_hash, 'user', TRUE)
                    RETURNING id, full_name, email, role
                """),
                {
                    "full_name": full_name,
                    "email": email,
                    "password_hash": hash_password(user.password)
                }
            )

            new_user = result.mappings().one()

            return {
                "message": "Registration successful",
                "user": {
                    "id": str(new_user["id"]),
                    "full_name": new_user["full_name"],
                    "email": new_user["email"],
                    "role": new_user["role"]
                }
            }

    except IntegrityError:
        raise HTTPException(
            status_code=409,
            detail="Email already registered"
        )


# USER LOGIN
@router.post("/login")
def login_user(user: UserLogin):

    email = str(user.email).strip().lower()

    with engine.connect() as connection:

        result = connection.execute(
            text("""
                SELECT id, full_name, email, password_hash, role, is_active
                FROM users
                WHERE LOWER(email) = :email
            """),
            {"email": email}
        ).mappings().first()

    if not result or not verify_password(
        user.password,
        result["password_hash"]
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )

    if not result["is_active"]:
        raise HTTPException(
            status_code=403,
            detail="Your account is inactive"
        )

    access_token = create_access_token({
        "sub": str(result["id"]),
        "email": result["email"],
        "role": result["role"]
    })

    return {
        "message": "Login successful",
        "access_token": access_token,
        "token_type": "bearer",
        "user": {
            "id": str(result["id"]),
            "full_name": result["full_name"],
            "email": result["email"],
            "role": result["role"]
        }
    }
# -----------------------------------------
# GET CURRENT AUTHENTICATED USER
# -----------------------------------------

@router.get("/me")
def get_my_profile(
    current_user: dict = Depends(get_current_user)
):
    return {
        "message": "Authenticated successfully",
        "user": current_user
    }