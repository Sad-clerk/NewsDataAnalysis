import unittest

from analysis import count_authors


class AuthorParserTests(unittest.TestCase):
    def test_single_author_with_agency(self):
        self.assertEqual(count_authors("Carla K. Johnson, AP"), 1)

    def test_two_authors_with_and(self):
        self.assertEqual(count_authors("Eric Tucker and Mary Clare Jalonick, AP"), 2)

    def test_three_authors_with_commas_and_and(self):
        self.assertEqual(count_authors("Mike Corder, Jill Lawless and Danica Kirka, AP"), 3)

    def test_name_suffix_is_not_author(self):
        self.assertEqual(count_authors("Jonathan Landrum, Jr., AP"), 1)

    def test_multiple_authors_with_ampersand(self):
        self.assertEqual(count_authors("Sankalp Phartiyal & Aditya Kalra, Reuters"), 2)

    def test_credentials_and_contributor_bio_are_ignored(self):
        self.assertEqual(
            count_authors("David L. Katz, M.D., M.P.H., ContributorFounder, True Health Initiative"),
            1,
        )

    def test_editor_and_writer_roles(self):
        self.assertEqual(
            count_authors("Writing by Patrick Johnston; Editing by Peter Graff, Reuters"),
            2,
        )

    def test_empty_and_agency_only_values_are_unknown(self):
        self.assertIsNone(count_authors(""))
        self.assertIsNone(count_authors("Reuters, Reuters"))

    def test_four_comma_separated_authors(self):
        self.assertEqual(
            count_authors("Marina Fang, Elyse Wanshel, Erin E. Evans, and Candice Frederick"),
            4,
        )

    def test_contributor_bio_after_multiple_authors(self):
        self.assertEqual(
            count_authors("Grace Ji-Sun Kim and Rev. Jesse Jackson, Contributors"),
            2,
        )


if __name__ == "__main__":
    unittest.main()
