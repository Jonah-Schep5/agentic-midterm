from vtgrants.names import given_compat, name_similarity, parse_name


def test_parse_last_first():
    n = parse_name("Gilbert, Elizabeth R.")
    assert n.last == "gilbert" and n.given == ("elizabeth", "r")


def test_parse_first_last_with_email_style_and_suffix():
    n = parse_name("Robert J. Bodnar Jr.", order="first_last")
    assert n.last == "bodnar" and n.given == ("robert", "j")


def test_parse_nih_upper_case():
    n = parse_name("RIDER, NICHOLAS L")
    assert n.last == "rider" and n.given == ("nicholas", "l")


def test_accents_and_quoted_nickname():
    assert parse_name('Wenjun "Rebecca" Cai', order="first_last") == parse_name("Cai, Wenjun")
    assert parse_name("Müller, José").last == "muller"


def test_particles_kept_in_surname():
    assert parse_name("Johannes van der Waals", order="first_last").last == "van der waals"


def test_middle_initial_conflict_rejected():
    a, b = parse_name("Smith, John A."), parse_name("Smith, John B.")
    assert name_similarity(a, b)[0] == 0


def test_middle_initial_absent_ok():
    assert name_similarity(parse_name("Smith, John A."), parse_name("John Smith", order="first_last"))[0] == 1.0


def test_initial_vs_full():
    s, basis = name_similarity(parse_name("Gugercin, S."), parse_name("Serkan Gugercin", order="first_last"))
    assert s == 0.7 and basis == "name:initial"


def test_nickname():
    assert name_similarity(parse_name("Moore, Ignacio T."), parse_name("Ignacio Moore", order="first_last"))[0] == 1.0
    assert given_compat(("bill",), ("william", "j"))[0]


def test_goes_by_middle_name():
    ok, strength = given_compat(("daniel",), ("thomas", "daniel"))
    assert ok and strength == "middle"


def test_hyphenated_surname_part_match():
    s, _ = name_similarity(parse_name("Garcia-Lopez, Maria"), parse_name("Maria Lopez", order="first_last"))
    assert 0 < s < 1.0


def test_different_first_names():
    assert name_similarity(parse_name("Zhu, Hongxiao"), parse_name("Hong Zhu", order="first_last"))[0] == 0


def test_hyphenated_given_name():
    s, basis = name_similarity(parse_name("Sun, Shu Ming"), parse_name("Shu-Ming Sun", order="first_last"))
    assert s == 1.0 and basis == "name:full"
