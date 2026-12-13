import pytest
from pydantic import ValidationError

from credit_default.schema import Customer


def test_valid_customer_and_optional_age(customer):
    assert Customer(**customer)
    customer["age"] = None
    assert Customer(**customer).age is None


@pytest.mark.parametrize("field,bad", [("sex", 2), ("education", 9), ("marriage", -1), ("pay_0", 12), ("LIMIT_BAL", 0),
                                        ("age", 5), ("Bill_amt1", -5), ("pay_amt3", 1e9)])
def test_out_of_range_values_are_rejected(customer, field, bad):
    customer[field] = bad
    with pytest.raises(ValidationError):
        Customer(**customer)


def test_unknown_and_missing_fields_are_rejected(customer):
    with pytest.raises(ValidationError):
        Customer(**customer, surprise=1)
    del customer["LIMIT_BAL"]
    with pytest.raises(ValidationError):
        Customer(**customer)
