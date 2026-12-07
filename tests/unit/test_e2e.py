import tempfile
from pathlib import Path
from textwrap import dedent

import pytest
from ops import CharmBase
from scenario import State
from utils import CRI_LIKE_PATH

from interface_tester import InterfaceTester
from interface_tester.collector import gather_test_spec_for_version
from interface_tester.errors import InvalidTestCaseError, SchemaValidationError
from interface_tester.interface_test import (
    InvalidTesterRunError,
    NoSchemaError,
    NoTesterInstanceError,
    Tester,
)


class LocalTester(InterfaceTester):
    _RAISE_IMMEDIATELY = True

    def _collect_interface_test_specs(self):
        return gather_test_spec_for_version(
            CRI_LIKE_PATH / "interfaces" / self._interface_name / f"v{self._interface_version}",
            interface_name=self._interface_name,
            version=self._interface_version,
        )


class DummiCharm(CharmBase):
    pass


@pytest.fixture
def interface_tester():
    interface_tester = LocalTester()
    interface_tester.configure(
        charm_type=DummiCharm,
        meta={
            "name": "dummi",
            # interface tests should be agnostic to endpoint names
            "provides": {
                "dead": {"interface": "tracing"},
                "mysql-1": {"interface": "mysql"},
                "mysql-2": {"interface": "mysql"},
            },
            "requires": {"beef-req": {"interface": "tracing"}},
        },
        state_template=State(leader=True),
    )
    yield interface_tester


def test_local_run(interface_tester):
    interface_tester.configure(
        interface_name="tracing",
        interface_version=42,
    )
    interface_tester.run()


def _setup_with_test_file(test_file: str, schema_file: str = None, interface: str = "tracing"):
    td = tempfile.TemporaryDirectory()
    temppath = Path(td.name)

    class TempDirTester(InterfaceTester):
        _RAISE_IMMEDIATELY = True

        def _collect_interface_test_specs(self):
            pth = temppath / "interfaces" / self._interface_name / f"v{self._interface_version}"

            test_dir = pth / "interface_tests"
            test_dir.mkdir(parents=True, exist_ok=True)
            test_provider = test_dir / "test_provider.py"
            test_provider.write_text(test_file)

            if schema_file:
                schema_path = pth / "schema.py"
                schema_path.write_text(schema_file)

            return gather_test_spec_for_version(
                pth,
                interface_name=self._interface_name,
                version=self._interface_version,
            )

    interface_tester = TempDirTester()
    interface_tester.configure(
        interface_name=interface,
        charm_type=DummiCharm,
        meta={
            "name": "dummi",
            # interface tests should be agnostic to endpoint names
            "provides": {
                "dead": {"interface": "tracing"},
                "mysql-1": {"interface": "mysql"},
                "mysql-2": {"interface": "mysql"},
            },
            "requires": {"beef-req": {"interface": "tracing"}},
        },
        state_template=State(leader=True),
    )

    return interface_tester


def test_error_if_skip_schema_before_run():
    tester = _setup_with_test_file(
        dedent(
            """
from scenario import State, Relation

from interface_tester.interface_test import Tester

def test_data_on_changed():
    t = Tester(State(
        relations={Relation(
            endpoint='foobadooble',  # should not matter
            interface='tracing',
            remote_app_name='remote',
            local_app_data={}
        )}
    ))
    t.skip_schema_validation()
"""
        )
    )

    with pytest.raises(InvalidTesterRunError):
        tester.run()


def test_error_if_not_relation_event():
    tester = _setup_with_test_file(
        dedent(
            """
from scenario import State, Relation

from interface_tester.interface_test import Tester

def test_data_on_changed():
    t = Tester(State(
        relations={Relation(
            endpoint='foobadooble',  # should not matter
            interface='tracing',
            remote_app_name='remote',
            local_app_data={}
        )}
    ))
    t.run("foobadooble-changed")
    t.skip_schema_validation()
"""
        )
    )

    with pytest.raises(InvalidTestCaseError) as e:
        tester.run()

    assert e.match(
        "Bad interface test specification: event foobadooble-changed is not a relation event."
    )


def test_error_if_assert_relation_data_empty_before_run():
    tester = _setup_with_test_file(
        dedent(
            """
from scenario import State, Relation

from interface_tester.interface_test import Tester

def test_data_on_changed():
    t = Tester(State(
        relations={Relation(
            endpoint='foobadooble',  # should not matter
            interface='tracing',
            remote_app_name='remote',
            local_app_data={}
        )}
    ))
    t.assert_relation_data_empty()
"""
        )
    )

    with pytest.raises(InvalidTesterRunError):
        tester.run()
    assert not Tester.__instance__


def _data_empty_test_file(local_unit_data):
    return dedent(
        f"""
from scenario import State, Relation

from interface_tester.interface_test import Tester

def test_data_empty():
    t = Tester(State(
        relations={{Relation(
            endpoint='foobadooble',  # should not matter
            interface='tracing',
            remote_app_name='remote',
            local_unit_data={local_unit_data!r},
        )}}
    ))
    t.run("axolotl-relation-changed")
    t.assert_relation_data_empty()
"""
    )


def test_assert_relation_data_empty_ignores_juju_managed_keys():
    juju_keys = {
        "egress-subnets": "192.0.2.1/32",
        "ingress-address": "192.0.2.1",
        "private-address": "192.0.2.1",
    }
    tester = _setup_with_test_file(_data_empty_test_file(juju_keys))
    tester.run()


def test_assert_relation_data_empty_fails_on_other_unit_keys():
    data = {"ingress-address": "192.0.2.1", "foo": "bar"}
    tester = _setup_with_test_file(_data_empty_test_file(data))
    with pytest.raises(SchemaValidationError, match=r"found \{'foo'\} keys set"):
        tester.run()


def test_error_if_assert_schema_valid_before_run():
    tester = _setup_with_test_file(
        dedent(
            """
from scenario import State, Relation

from interface_tester.interface_test import Tester

def test_data_on_changed():
    t = Tester(State(
        relations={Relation(
            endpoint='foobadooble',  # should not matter
            interface='tracing',
            remote_app_name='remote',
            local_app_data={}
        )}
    ))
    t.assert_schema_valid()
"""
        )
    )

    with pytest.raises(InvalidTesterRunError):
        tester.run()


@pytest.mark.parametrize("event_type", ["changed", "departed", "broken", "joined", "created"])
def test_run_with_charmevents(event_type):
    tester = _setup_with_test_file(
        dedent(
            f"""
from scenario import State, Relation
from scenario.context import CharmEvents

from interface_tester.interface_test import Tester

def test_data_on_changed():
    relation = Relation(
        endpoint='foobadooble',
        interface='tracing',
        remote_app_name='remote',
        local_app_data={{}},
    )
    t = Tester(State(relations={{relation}}))
    state_out = t.run(CharmEvents.relation_{event_type}(relation))
    t.assert_schema_valid()
"""
        )
    )

    with pytest.raises(NoSchemaError):
        tester.run()


def test_error_if_assert_schema_without_schema():
    tester = _setup_with_test_file(
        dedent(
            """
from scenario import State, Relation

from interface_tester.interface_test import Tester

def test_data_on_changed():
    t = Tester(State(
        relations={Relation(
            endpoint='foobadooble',  # should not matter
            interface='tracing',
            remote_app_name='remote',
            local_app_data={}
        )}
    ))
    state_out = t.run("axolotl-relation-changed")
    t.assert_schema_valid()
"""
        )
    )

    with pytest.raises(NoSchemaError):
        tester.run()


def test_error_if_return_before_schema_call():
    tester = _setup_with_test_file(
        dedent(
            """
from scenario import State, Relation

from interface_tester.interface_test import Tester

def test_data_on_changed():
    t = Tester(State(
        relations={Relation(
            endpoint='foobadooble',  # should not matter
            interface='tracing',
            remote_app_name='remote',
            local_app_data={}
        )}
    ))
    state_out = t.run("axolotl-relation-changed")
"""
        )
    )

    with pytest.raises(InvalidTesterRunError):
        tester.run()


def test_error_if_return_without_run():
    tester = _setup_with_test_file(
        dedent(
            """
from scenario import State, Relation

from interface_tester.interface_test import Tester

def test_data_on_changed():
    t = Tester(State(
        relations={Relation(
            endpoint='foobadooble',  # should not matter
            interface='tracing',
            remote_app_name='remote',
            local_app_data={}
        )}
    ))
    
"""
        )
    )

    with pytest.raises(InvalidTesterRunError):
        tester.run()


def test_error_if_return_without_tester_init():
    tester = _setup_with_test_file(
        dedent(
            """
from scenario import State, Relation

from interface_tester.interface_test import Tester

def test_data_on_changed():
    pass
    
"""
        )
    )

    with pytest.raises(NoTesterInstanceError):
        tester.run()


@pytest.mark.parametrize(
    "endpoint", ("foo-one", "prometheus-scrape", "foobadoodle", "foo-one-two")
)
@pytest.mark.parametrize("evt_type", ("changed", "created", "joined", "departed", "broken"))
def test_valid_run(endpoint, evt_type):
    tester = _setup_with_test_file(
        dedent(
            f"""
 from scenario import State, Relation

 from interface_tester.interface_test import Tester
 from interface_tester.schema_base import DataBagSchema

 def test_data_on_changed():
     t = Tester(State(
         relations={{Relation(
             endpoint='{endpoint}',  # should not matter
             interface='tracing',
             remote_app_name='remote',
             local_app_data={{}}
         )}}
     ))
     state_out = t.run("{endpoint}-relation-{evt_type}")
     t.assert_schema_valid(schema=DataBagSchema())
 """
        )
    )

    tester.run()


def test_valid_run_default_schema():
    tester = _setup_with_test_file(
        dedent(
            """
 from scenario import State, Relation

 from interface_tester.interface_test import Tester
 from interface_tester.schema_base import DataBagSchema

 def test_data_on_changed():
     t = Tester(State(
         relations={Relation(
             endpoint='foobadooble',  # should not matter
             interface='tracing',
             remote_app_name='remote',
             local_app_data={"foo":"1"},
             local_unit_data={"bar": "smackbeef"}
         )}
     ))
     state_out = t.run("axolotl-relation-changed")
     t.assert_schema_valid()
 """
        ),
        schema_file=dedent(
            """
from interface_tester.interface_test import Tester
from interface_tester.schema_base import DataBagSchema, BaseModel
 
class Foo(BaseModel):
    foo:int=1 
class Bar(BaseModel):
    bar:str
    
class ProviderSchema(DataBagSchema):
    unit: Bar
    app: Foo
"""
        ),
    )

    tester.run()


def test_default_schema_validation_failure():
    tester = _setup_with_test_file(
        dedent(
            """
 from scenario import State, Relation

 from interface_tester.interface_test import Tester
 from interface_tester.schema_base import DataBagSchema

 def test_data_on_changed():
     t = Tester(State(
         relations={Relation(
             endpoint='foobadooble',  # should not matter
             interface='tracing',
             remote_app_name='remote',
             local_app_data={"foo":"abc"},
             local_unit_data={"bar": "smackbeef"}
         )}
     ))
     state_out = t.run("axolotl-relation-changed")
     t.assert_schema_valid()
 """
        ),
        schema_file=dedent(
            """
    from interface_tester.interface_test import Tester
    from interface_tester.schema_base import DataBagSchema, BaseModel

    class Foo(BaseModel):
        foo:int=1 
    class Bar(BaseModel):
        bar:str

    class ProviderSchema(DataBagSchema):
        unit: Bar
        app: Foo
    """
        ),
    )

    with pytest.raises(SchemaValidationError):
        tester.run()


def test_valid_run_custom_schema():
    tester = _setup_with_test_file(
        dedent(
            """
 from scenario import State, Relation

 from interface_tester.interface_test import Tester
 from interface_tester.schema_base import DataBagSchema, BaseModel
 
 class Foo(BaseModel):
    foo:int=1 
 class Bar(BaseModel):
    bar:str
    
 class FooBarSchema(DataBagSchema):
     unit: Bar
     app: Foo
     
 def test_data_on_changed():
     t = Tester(State(
         relations={Relation(
             endpoint='foobadooble',  # should not matter
             interface='tracing',
             remote_app_name='remote',
             local_app_data={"foo":"1"},
             local_unit_data={"bar": "smackbeef"}
         )}
     ))
     state_out = t.run("axolotl-relation-changed")
     t.assert_schema_valid(schema=FooBarSchema)
 """
        )
    )

    tester.run()


def test_invalid_custom_schema():
    tester = _setup_with_test_file(
        dedent(
            """
 from scenario import State, Relation

 from interface_tester.interface_test import Tester
 from interface_tester.schema_base import DataBagSchema, BaseModel

 class Foo(BaseModel):
    foo:int=1 
 class Bar(BaseModel):
    bar:str

 class FooBarSchema(DataBagSchema):
     unit: Bar
     app: Foo

 def test_data_on_changed():
     t = Tester(State(
         relations={Relation(
             endpoint='foobadooble',  # should not matter
             interface='tracing',
             remote_app_name='remote',
             local_app_data={"foo":"abc"},
             local_unit_data={"bar": "smackbeef"}
         )}
     ))
     state_out = t.run("axolotl-relation-changed")
     t.assert_schema_valid(schema=FooBarSchema)
 """
        )
    )
    with pytest.raises(SchemaValidationError):
        tester.run()


@pytest.mark.parametrize("endpoint", ("mysql-1", "mysql-2"))
@pytest.mark.parametrize("evt_type", ("changed", "created", "joined", "departed", "broken"))
def test_multiple_endpoints(endpoint, evt_type):
    tester = _setup_with_test_file(
        dedent(
            f"""
 from scenario import State, Relation

 from interface_tester.interface_test import Tester
 from interface_tester.schema_base import DataBagSchema

 def test_data_on_changed():
     t = Tester(State(
         relations={{Relation(
             endpoint='foobadoodle-doo',  # should not matter
             interface='mysql',
             remote_app_name='remote',
             local_app_data={{}}
         )}}
     ))
     state_out = t.run("{endpoint}-relation-{evt_type}")
     t.assert_schema_valid(schema=DataBagSchema())
 """
        ),
        interface="mysql",
    )

    tests = tuple(tester._yield_tests())
    # dummicharm is a provider of two mysql-interface endpoints called mysql-1 and mysql-2,
    # so we have two tests
    assert len(tests) == 2
    assert set(t[1] for t in tests) == {"provider"}
    assert [t[3] for t in tests] == ["mysql-1", "mysql-2"]

    tester.run()
