from app.knowledge import load_resources, load_roles
from app.skills import BY_NAME

ROLES = load_roles()
RESOURCES = load_resources()


def test_all_roles_parsed():
    assert len(ROLES) >= 8
    for role in ROLES.values():
        assert role.title and role.aliases
        assert len(role.core) >= 5, role.id
        assert role.nice, role.id
        assert len(role.projects) >= 2, role.id
        assert role.bullets("Interview Focus"), role.id


def test_role_skills_use_canonical_names():
    for role in ROLES.values():
        for skill in role.core + role.nice + [s for p in role.projects for s in p.skills]:
            assert skill.lower() in BY_NAME, f"{role.id}: '{skill}' is not in the skill catalog"


def test_every_catalog_skill_has_a_resource():
    missing = [s.name for s in BY_NAME.values() if s.name not in RESOURCES]
    assert not missing, f"no learning resources for: {missing}"


def test_resources_are_well_formed():
    for res in RESOURCES.values():
        assert res.skill.lower() in BY_NAME, res.skill
        assert res.why and res.practice, res.skill
        assert res.links, res.skill
        for _, url in res.links:
            assert url.startswith("https://"), url
