"""Seed synthetic demo data: organization, teacher, students, subject, class, enrollments.

All data is clearly synthetic (slug `demo-college`, emails under the reserved `.invalid`
TLD which can never receive email). Idempotent: re-running reuses existing records.
Refuses to run when APP_ENV=production.

Usage:
    uv run python -m scripts.seed_demo_data
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from app.auth.passwords import hash_password
from app.repositories.academics import ClassRepository, EnrollmentRepository, SubjectRepository
from app.repositories.identity import OrganizationRepository, UserRepository
from infrastructure.mongodb.client import Mongo
from scripts._common import LOCAL_MONGO_URI, banner, load_settings, run, table

DEMO_ORG_SLUG = "demo-college"
DEMO_PASSWORD = "DemoPass!12345"  # synthetic demo credential, printed on purpose

DEMO_STUDENTS = [
    ("student1@demo.invalid", "Asha Demo"),
    ("student2@demo.invalid", "Rohan Demo"),
]


async def seed(mongo: Mongo | None = None, *, now: datetime | None = None, settings: Any = None) -> dict[str, Any]:
    """Create (or reuse) the demo org/teacher/students/class/subject/enrollments.

    Pass an existing `Mongo` instance to share the caller's connection (used by
    run_agentic_demo); otherwise one is opened and closed here. `settings` overrides
    the `.env`-derived settings (used by the CLI flags).
    """
    settings = settings or load_settings()
    owns_mongo = mongo is None
    if owns_mongo:
        if not settings.mongodb_configured:
            raise RuntimeError("MONGODB_URI is not configured.")
        mongo = Mongo.from_settings(settings)
    assert mongo is not None
    now = now or datetime.now(UTC)

    orgs = OrganizationRepository(mongo.db)
    users = UserRepository(mongo.db)
    subjects = SubjectRepository(mongo.db)
    classes = ClassRepository(mongo.db)
    enrollments = EnrollmentRepository(mongo.db)

    try:
        org = next((o for o in await orgs.find_many({"slug": DEMO_ORG_SLUG}, limit=1)), None)
        created_org = False
        if org is None:
            org = await orgs.create("MyAI Demo College", DEMO_ORG_SLUG, now)
            created_org = True

        async def upsert_user(email: str, name: str, role: str) -> dict[str, Any]:
            existing = await users.get_by_email(email)
            if existing:
                return existing
            return await users.create(
                org_id=org["id"],
                email=email,
                name=name,
                role=role,
                password_hash=hash_password(DEMO_PASSWORD),
                now=now,
            )

        teacher = await upsert_user("teacher@demo.invalid", "Tara Demo (Teacher)", "teacher")
        students = [await upsert_user(email, name, "student") for email, name in DEMO_STUDENTS]

        subject = next(
            (s for s in await subjects.find_many({"org_id": org["id"], "code": "PHY101"}, limit=1)), None
        )
        if subject is None:
            subject = await subjects.create(org_id=org["id"], name="Introductory Physics", code="PHY101", now=now)

        klass = next((k for k in await classes.find_many({"org_id": org["id"], "name": "PHY-101 A"}, limit=1)), None)
        if klass is None:
            klass = await classes.create(
                org_id=org["id"],
                subject_id=subject["id"],
                name="PHY-101 A",
                teacher_ids=[teacher["id"]],
                now=now,
            )

        enrolled: list[str] = []
        for student in students:
            existing = await enrollments.find_many(
                {"class_id": klass["id"], "student_id": student["id"]}, limit=1
            )
            if not existing:
                await enrollments.enroll(org_id=org["id"], class_id=klass["id"], student_id=student["id"], now=now)
            enrolled.append(student["id"])

        return {
            "org_id": org["id"],
            "org_created": created_org,
            "teacher": {"id": teacher["id"], "email": teacher["email"]},
            "students": [{"id": s["id"], "email": s["email"]} for s in students],
            "subject_id": subject["id"],
            "class_id": klass["id"],
            "enrolled": enrolled,
        }
    finally:
        if owns_mongo:
            await mongo.close()


async def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Seed synthetic demo data (idempotent, never real student data).")
    parser.add_argument("--database", default=None, help="Target database (default: MONGODB_DATABASE from .env).")
    parser.add_argument("--local", action="store_true", help="Seed the local MongoDB instead of MONGODB_URI.")
    args = parser.parse_args(argv)

    base = load_settings()
    overrides: dict[str, Any] = {}
    if args.database:
        overrides["mongodb_database"] = args.database
    if args.local:
        overrides["mongodb_uri"] = LOCAL_MONGO_URI
    settings = load_settings(**overrides)

    # Refuse to write synthetic accounts into the production database implicitly.
    explicit_target = bool(args.local or (args.database and args.database != base.mongodb_database))
    if settings.app_env == "production" and not explicit_target:
        print("[blocked] Refusing to seed demo data into the production database with APP_ENV=production.")
        print("          Pick an explicit target, e.g.:  --local --database myai_college_demo")
        return 1

    banner("seed_demo_data (synthetic)")
    print(f"target: {settings.mongodb_database} @ {('local MongoDB' if args.local else settings.mongodb_uri.split('@')[-1])}")
    if settings.mongodb_database == base.mongodb_database and not args.local:
        print("[note] target equals MONGODB_DATABASE - data goes into that database.")
    result = await seed(settings=settings)
    table(
        ["entity", "id / value"],
        [
            ["organization", f"{result['org_id']} (created={result['org_created']})"],
            ["teacher", f"{result['teacher']['email']} ({result['teacher']['id']})"],
            ["students", ", ".join(s["email"] for s in result["students"])],
            ["subject", result["subject_id"]],
            ["class", result["class_id"]],
            ["enrollments", len(result["enrolled"])],
        ],
    )
    print(f"\ndemo password (synthetic, safe to share): {DEMO_PASSWORD}")
    print("Emails use the reserved .invalid TLD - these accounts can never receive email.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(main))
