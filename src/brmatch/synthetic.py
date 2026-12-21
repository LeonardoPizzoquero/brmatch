"""Synthetic Brazilian people records with known duplicates, for testing and
benchmarking record matching without touching personal data.

Every record carries ``entity_id``, the ground truth: records with the same
``entity_id`` describe the same (fictional) person. Duplicates are corrupted
the way real registrations drift apart: missing accents, abbreviated or dropped
middle names, typos, CPF typed with a wrong digit, day and month swapped,
phones without the ninth digit, abbreviated street types, people who moved,
"SURNAME, Given" order, nicknames and surnames changed by marriage.

Hard negatives are built in: common names repeat across different people,
households share surname and address, and some relatives share one e-mail.

Two profiles exist. ``standard`` is the development distribution; ``shifted``
has more typos, more missing CPFs and more moves, to check that a matcher
generalizes instead of fitting one error distribution.
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass, fields
from datetime import date, timedelta

from brmatch.documents import cpf_check_digits
from brmatch.text import strip_accents

FIELDS = (
    "record_id", "entity_id", "name", "cpf", "birth_date", "phone", "email",
    "street", "number", "complement", "neighborhood", "city", "state", "cep",
)  # fmt: skip

FEMALE_NAMES = (
    "Maria", "Ana", "Francisca", "Antônia", "Adriana", "Juliana", "Márcia", "Fernanda", "Patrícia",
    "Aline", "Sandra", "Camila", "Amanda", "Bruna", "Jéssica", "Letícia", "Júlia", "Luciana", "Vanessa",
    "Mariana", "Gabriela", "Vera", "Larissa", "Cláudia", "Beatriz", "Luana", "Rita", "Sônia", "Renata",
    "Eliane", "Josefa", "Simone", "Natália", "Cristiane", "Carla", "Débora", "Rosângela", "Jaqueline",
    "Daniela", "Aparecida", "Fabiana", "Lúcia", "Raquel", "Ângela", "Isabel", "Kátia", "Tatiane",
)  # fmt: skip
MALE_NAMES = (
    "José", "João", "Antônio", "Francisco", "Carlos", "Paulo", "Pedro", "Lucas", "Luiz", "Marcos",
    "Gabriel", "Rafael", "Daniel", "Marcelo", "Bruno", "Eduardo", "Felipe", "Raimundo", "Rodrigo",
    "Manoel", "Mateus", "André", "Fernando", "Fábio", "Leonardo", "Gustavo", "Guilherme", "Leandro",
    "Tiago", "Anderson", "Ricardo", "Márcio", "Jorge", "Sebastião", "Alexandre", "Roberto", "Diego",
    "Vítor", "Sérgio", "Cláudio", "Geraldo", "Adriano", "Luciano", "Júlio", "Renato", "Vinícius",
    "Rogério", "Samuel", "Ronaldo", "Mário", "Flávio", "Douglas", "Igor", "Davi", "Miguel", "Wagner",
)  # fmt: skip
SURNAMES = (
    ("da", "Silva"), ("dos", "Santos"), ("de", "Oliveira"), ("de", "Souza"), ("", "Rodrigues"),
    ("", "Ferreira"), ("", "Alves"), ("", "Pereira"), ("", "Lima"), ("", "Gomes"), ("da", "Costa"),
    ("", "Ribeiro"), ("", "Martins"), ("de", "Carvalho"), ("de", "Almeida"), ("", "Lopes"),
    ("", "Soares"), ("", "Fernandes"), ("", "Vieira"), ("", "Barbosa"), ("da", "Rocha"), ("", "Dias"),
    ("do", "Nascimento"), ("de", "Andrade"), ("", "Moreira"), ("", "Nunes"), ("", "Marques"),
    ("", "Machado"), ("", "Mendes"), ("de", "Freitas"), ("", "Cardoso"), ("", "Ramos"),
    ("", "Gonçalves"), ("", "Santana"), ("", "Teixeira"), ("de", "Araújo"), ("de", "Moura"),
    ("", "Monteiro"), ("", "Cavalcanti"), ("", "Pinto"), ("", "Correia"), ("", "Batista"),
    ("", "Campos"), ("da", "Cunha"), ("dos", "Reis"), ("de", "Melo"), ("de", "Castro"), ("de", "Jesus"),
    ("", "Barros"), ("de", "Azevedo"),
)  # fmt: skip
# (city, state, area code, first CEP, last CEP) - plausible ranges for synthetic data, not a CEP database.
CITIES = (
    ("São Paulo", "SP", "11", 1000000, 5999999), ("Rio de Janeiro", "RJ", "21", 20000000, 23799999),
    ("Belo Horizonte", "MG", "31", 30000000, 31999999), ("Salvador", "BA", "71", 40000000, 42499999),
    ("Fortaleza", "CE", "85", 60000000, 61599999), ("Recife", "PE", "81", 50000000, 52999999),
    ("Porto Alegre", "RS", "51", 90000000, 91999999), ("Curitiba", "PR", "41", 80000000, 82999999),
    ("Manaus", "AM", "92", 69000000, 69099999), ("Belém", "PA", "91", 66000000, 66999999),
    ("Goiânia", "GO", "62", 74000000, 74899999), ("Brasília", "DF", "61", 70000000, 72799999),
    ("Campinas", "SP", "19", 13000000, 13139999), ("Florianópolis", "SC", "48", 88000000, 88099999),
    ("São Luís", "MA", "98", 65000000, 65109999), ("João Pessoa", "PB", "83", 58000000, 58099999),
)  # fmt: skip
STREET_TYPES = (("Rua", "R."), ("Avenida", "Av."), ("Travessa", "Tv."), ("Alameda", "Al."))
STREET_NAMES = (
    "das Flores", "Sete de Setembro", "XV de Novembro", "Tiradentes", "Brasil", "Getúlio Vargas",
    "Santos Dumont", "Dom Pedro II", "São João", "Marechal Deodoro", "Rui Barbosa", "Castro Alves",
    "Duque de Caxias", "Floriano Peixoto", "Barão do Rio Branco", "das Palmeiras", "dos Andradas",
    "da Independência", "Doutor João Pessoa", "Presidente Kennedy", "Coronel Antônio Prado",
    "José Bonifácio", "Princesa Isabel", "Santa Catarina", "Bahia", "Minas Gerais", "Paraná",
)  # fmt: skip
NEIGHBORHOODS = (
    "Centro", "Jardim América", "Vila Nova", "Santa Maria", "Boa Vista", "São José", "Bela Vista",
    "Jardim das Flores", "Vila Mariana", "Liberdade", "Parque Industrial", "Jardim Europa",
    "Cidade Nova", "Santo Antônio", "Vila Esperança", "Morada do Sol",
)  # fmt: skip
NICKNAMES = {
    "José": "Zé", "Francisco": "Chico", "Antônio": "Toninho", "Eduardo": "Edu", "Fernando": "Nando",
    "Roberto": "Beto", "Carlos": "Carlinhos", "Rafael": "Rafa", "Gabriela": "Gabi", "Fernanda": "Nanda",
    "Patrícia": "Paty", "Mariana": "Mari", "Daniela": "Dani", "Raimundo": "Mundinho", "Sebastião": "Tião",
}  # fmt: skip
SHARED_FAMILY_EMAIL_RATE = 0.1  # relatives who register with the family's single e-mail
EMAIL_DOMAINS = ("gmail.com", "hotmail.com", "outlook.com", "yahoo.com.br", "uol.com.br", "bol.com.br")
ADDRESS_ABBREVIATIONS = {
    "Doutor": "Dr.", "Presidente": "Pres.", "Marechal": "Mal.", "Coronel": "Cel.", "Santa": "Sta.",
}  # fmt: skip


@dataclass(frozen=True)
class Profile:
    """Probabilities of each corruption when a duplicate record is produced."""

    strip_accents: float
    uppercase: float
    abbreviate_middle: float
    drop_middle: float
    drop_particle: float
    name_typo: float
    cpf_missing: float
    cpf_typo: float
    cpf_unformatted: float
    birth_missing: float
    birth_swap_day_month: float
    birth_iso_format: float
    phone_missing: float
    phone_old_format: float
    phone_international: float
    email_missing: float
    email_other_domain: float
    moved: float
    street_abbreviated: float
    neighborhood_missing: float
    cep_unformatted: float
    surname_first: float  # "SILVA, MARIA APARECIDA"
    nickname: float  # "Zé" for José, "Chico" for Francisco
    married_name: float  # a surname added or replaced after marriage


PROFILES = {
    "standard": Profile(
        strip_accents=0.4, uppercase=0.2, abbreviate_middle=0.2, drop_middle=0.2, drop_particle=0.3,
        name_typo=0.15, cpf_missing=0.25, cpf_typo=0.05, cpf_unformatted=0.5, birth_missing=0.1,
        birth_swap_day_month=0.05, birth_iso_format=0.3, phone_missing=0.2, phone_old_format=0.1,
        phone_international=0.2, email_missing=0.3, email_other_domain=0.15, moved=0.15,
        street_abbreviated=0.5, neighborhood_missing=0.2, cep_unformatted=0.4,
        surname_first=0.05, nickname=0.03, married_name=0.03,
    ),
    "shifted": Profile(
        strip_accents=0.6, uppercase=0.4, abbreviate_middle=0.3, drop_middle=0.3, drop_particle=0.4,
        name_typo=0.3, cpf_missing=0.45, cpf_typo=0.1, cpf_unformatted=0.6, birth_missing=0.2,
        birth_swap_day_month=0.1, birth_iso_format=0.5, phone_missing=0.35, phone_old_format=0.2,
        phone_international=0.3, email_missing=0.5, email_other_domain=0.25, moved=0.3,
        street_abbreviated=0.6, neighborhood_missing=0.35, cep_unformatted=0.6,
        surname_first=0.15, nickname=0.1, married_name=0.1,
    ),
}  # fmt: skip


CLEAN = Profile(**dict.fromkeys(PROFILES["standard"].__dataclass_fields__, 0.0))


@dataclass
class Person:
    female: bool
    first: str
    middle: str
    surnames: list[tuple[str, str]]  # (particle, surname)
    cpf: str
    birth: date
    mobile: str  # 11 digits, area code + 9 digits
    email_user: str
    email_domain: str
    street_type: str
    street_name: str
    number: str
    complement: str
    neighborhood: str
    city: str
    state: str
    cep: str


def _zipf_choice(rng: random.Random, items: tuple[object, ...], exponent: float = 1.0) -> int:
    weights = [1 / (i + 1) ** exponent for i in range(len(items))]
    return rng.choices(range(len(items)), weights)[0]


def _random_cpf(rng: random.Random) -> str:
    base = "".join(rng.choice(string.digits) for _ in range(9))
    while len(set(base)) == 1:
        base = "".join(rng.choice(string.digits) for _ in range(9))
    return base + cpf_check_digits(base)


def _address(rng: random.Random) -> dict[str, str]:
    city, state, area, cep_lo, cep_hi = CITIES[_zipf_choice(rng, CITIES, 0.8)]
    full_type, _ = rng.choice(STREET_TYPES)
    complement = rng.choice(
        ["", "", "", f"Apto {rng.randint(1, 30)}{rng.randint(1, 4):02d}", "Casa 2", "Fundos"]
    )
    return {
        "street_type": full_type,
        "street_name": rng.choice(STREET_NAMES),
        "number": str(rng.randint(1, 3500)),
        "complement": complement,
        "neighborhood": rng.choice(NEIGHBORHOODS),
        "city": city,
        "state": state,
        "area": area,
        "cep": f"{rng.randint(cep_lo, cep_hi):08d}",
    }


def _unique_email_user(rng: random.Random, base: str, taken: set[str]) -> str:
    user = base if rng.random() < 0.5 else f"{base}{rng.randint(1, 99)}"
    while user in taken:
        user = f"{base}{rng.randint(1, 9999)}"
    taken.add(user)
    return user


def _person(
    rng: random.Random,
    household: dict[str, str] | None,
    family: tuple[str, str] | None,
    taken_emails: set[str],
) -> Person:
    female = rng.random() < 0.5
    names = FEMALE_NAMES if female else MALE_NAMES
    first = names[_zipf_choice(rng, names, 0.9)]
    middle = names[_zipf_choice(rng, names, 0.7)] if rng.random() < 0.6 else ""
    if middle == first:
        middle = ""
    last = family or SURNAMES[_zipf_choice(rng, SURNAMES, 0.8)]
    surnames = [last] if rng.random() < 0.5 else [SURNAMES[_zipf_choice(rng, SURNAMES, 0.8)], last]
    if len(surnames) == 2 and surnames[0] == surnames[1]:
        surnames = [last]
    address = household or _address(rng)
    birth = date(1940, 1, 1) + timedelta(days=rng.randint(0, 365 * 65))
    user = _unique_email_user(rng, strip_accents(f"{first}.{last[1]}".lower()), taken_emails)
    return Person(
        female=female, first=first, middle=middle, surnames=surnames, cpf=_random_cpf(rng), birth=birth,
        mobile=address["area"] + "9" + f"{rng.randint(0, 99999999):08d}",
        email_user=user, email_domain=rng.choice(EMAIL_DOMAINS),
        street_type=address["street_type"], street_name=address["street_name"], number=address["number"],
        complement=address["complement"], neighborhood=address["neighborhood"], city=address["city"],
        state=address["state"], cep=address["cep"],
    )  # fmt: skip


def _full_name(p: Person) -> str:
    parts = [p.first, p.middle] if p.middle else [p.first]
    for particle, surname in p.surnames:
        parts += [particle, surname] if particle else [surname]
    return " ".join(parts)


def _typo(rng: random.Random, text: str) -> str:
    letters = [i for i, c in enumerate(text) if c.isalpha()]
    if len(letters) < 4:
        return text
    i = rng.choice(letters[1:])
    op = rng.choice(("delete", "swap", "replace", "double"))
    if op == "delete":
        return text[:i] + text[i + 1 :]
    if op == "swap" and i + 1 < len(text) and text[i + 1].isalpha():
        return text[:i] + text[i + 1] + text[i] + text[i + 2 :]
    if op == "double":
        return text[:i] + text[i] + text[i:]
    return text[:i] + rng.choice("aeiourstnmlcd") + text[i + 1 :]


def _render_name(rng: random.Random, p: Person, prof: Profile) -> str:
    first = NICKNAMES[p.first] if p.first in NICKNAMES and rng.random() < prof.nickname else p.first
    surnames = list(p.surnames)
    if p.female and rng.random() < prof.married_name:
        spouse = SURNAMES[_zipf_choice(rng, SURNAMES, 0.8)]
        surnames = [*surnames, spouse] if rng.random() < 0.5 else [*surnames[:-1], spouse]
    middle = p.middle
    if middle and rng.random() < prof.abbreviate_middle:
        middle = middle[0] + "."
    elif middle and rng.random() < prof.drop_middle:
        middle = ""
    given = [first, middle] if middle else [first]
    family: list[str] = []
    for particle, surname in surnames:
        keep_particle = bool(particle) and rng.random() >= prof.drop_particle
        family += [particle, surname] if keep_particle else [surname]
    if rng.random() < prof.surname_first:
        name = f"{family[-1]}, {' '.join(given + family[:-1])}"
    else:
        name = " ".join(given + family)
    if rng.random() < prof.name_typo:
        name = _typo(rng, name)
    if rng.random() < prof.strip_accents:
        name = strip_accents(name)
    return name.upper() if rng.random() < prof.uppercase else name


def _render_cpf(rng: random.Random, p: Person, prof: Profile) -> str:
    cpf = p.cpf
    if rng.random() < prof.cpf_typo:
        i = rng.randrange(11)
        cpf = cpf[:i] + str((int(cpf[i]) + rng.randint(1, 9)) % 10) + cpf[i + 1 :]
    if rng.random() < prof.cpf_missing:
        return ""
    return cpf if rng.random() < prof.cpf_unformatted else f"{cpf[:3]}.{cpf[3:6]}.{cpf[6:9]}-{cpf[9:]}"


def _render_birth(rng: random.Random, p: Person, prof: Profile) -> str:
    birth = p.birth
    if rng.random() < prof.birth_swap_day_month and birth.day <= 12:
        birth = date(birth.year, birth.day, birth.month)
    if rng.random() < prof.birth_missing:
        return ""
    return birth.isoformat() if rng.random() < prof.birth_iso_format else birth.strftime("%d/%m/%Y")


def _render_phone(rng: random.Random, p: Person, prof: Profile) -> str:
    area, number = p.mobile[:2], p.mobile[2:]
    if rng.random() < prof.phone_old_format:
        number = number[1:]
    if rng.random() < prof.phone_missing:
        return ""
    if rng.random() < prof.phone_international:
        return f"+55 {area} {number}"
    return f"({area}) {number[:-4]}-{number[-4:]}"


def _render_email(rng: random.Random, p: Person, prof: Profile) -> str:
    domain = rng.choice(EMAIL_DOMAINS) if rng.random() < prof.email_other_domain else p.email_domain
    return "" if rng.random() < prof.email_missing else f"{p.email_user}@{domain}"


def _render_address(rng: random.Random, p: Person, prof: Profile) -> dict[str, str]:
    address = {
        "street_type": p.street_type, "street_name": p.street_name, "number": p.number,
        "complement": p.complement, "neighborhood": p.neighborhood, "city": p.city, "state": p.state,
        "cep": p.cep,
    }  # fmt: skip
    if rng.random() < prof.moved:
        address = _address(rng)
    street_type, street_name = address["street_type"], address["street_name"]
    if rng.random() < prof.street_abbreviated:
        street_type = dict(STREET_TYPES)[street_type]
        for word, short in ADDRESS_ABBREVIATIONS.items():
            street_name = street_name.replace(word, short)
    cep = address["cep"]
    return {
        "street": f"{street_type} {street_name}",
        "number": address["number"],
        "complement": address["complement"],
        "neighborhood": "" if rng.random() < prof.neighborhood_missing else address["neighborhood"],
        "city": address["city"],
        "state": address["state"],
        "cep": cep if rng.random() < prof.cep_unformatted else f"{cep[:5]}-{cep[5:]}",
    }


def _render(rng: random.Random, p: Person, prof: Profile) -> dict[str, str]:
    """One record for a person, corrupted according to ``prof`` (``CLEAN`` renders the original)."""
    return {
        "name": _render_name(rng, p, prof),
        "cpf": _render_cpf(rng, p, prof),
        "birth_date": _render_birth(rng, p, prof),
        "phone": _render_phone(rng, p, prof),
        "email": _render_email(rng, p, prof),
        **_render_address(rng, p, prof),
    }


@dataclass(frozen=True)
class GeneratorConfig:
    entities: int = 1000
    duplicate_rate: float = 0.3  # share of people with at least one duplicate record
    max_duplicates: int = 3
    household_rate: float = 0.15  # share of people who live with a relative also in the data
    profile: str = "standard"
    seed: int = 0


def generate_people(config: GeneratorConfig | None = None) -> list[dict[str, str]]:
    """Generate shuffled people records; ``entity_id`` is the ground truth."""
    cfg = config or GeneratorConfig()
    if cfg.profile not in PROFILES:
        raise ValueError(f"unknown profile {cfg.profile!r}; choose one of {', '.join(PROFILES)}")
    rng = random.Random(cfg.seed)
    profile = PROFILES[cfg.profile]
    people: list[Person] = []
    taken_emails: set[str] = set()
    while len(people) < cfg.entities:
        person = _person(rng, None, None, taken_emails)
        people.append(person)
        if rng.random() < cfg.household_rate and len(people) < cfg.entities:
            household = {
                "street_type": person.street_type, "street_name": person.street_name, "number": person.number,
                "complement": person.complement, "neighborhood": person.neighborhood, "city": person.city,
                "state": person.state, "cep": person.cep, "area": person.mobile[:2],
            }  # fmt: skip
            relative = _person(rng, household, person.surnames[-1], taken_emails)
            if rng.random() < SHARED_FAMILY_EMAIL_RATE:
                relative.email_user, relative.email_domain = person.email_user, person.email_domain
            people.append(relative)

    records: list[dict[str, str]] = []
    for entity, person in enumerate(people):
        records.append({"entity_id": str(entity), **_render(rng, person, CLEAN)})
        if rng.random() < cfg.duplicate_rate:
            for _ in range(rng.randint(1, cfg.max_duplicates)):
                records.append({"entity_id": str(entity), **_render(rng, person, profile)})
    rng.shuffle(records)
    return [{"record_id": str(i), **r} for i, r in enumerate(records)]


def profile_names() -> list[str]:
    return list(PROFILES)


def profile_fields() -> list[str]:
    return [f.name for f in fields(Profile)]
