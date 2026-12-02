"""Upgrade databases stamped by the fork before the upstream merge."""

from alembic import command
import sqlalchemy

from sky import global_user_state
from sky.utils.db import migration_utils


def test_global_upgrade_replays_volume_migration_and_keeps_autodown(tmp_path):
    """A fork database at revision 022 keeps its autodown intent and resizes."""
    with sqlalchemy.create_engine(
            f'sqlite:///{tmp_path}/state.db').connect() as connection:
        engine = connection.engine
        section = migration_utils.GLOBAL_USER_STATE_DB_NAME
        config = migration_utils.get_alembic_config(engine, section)
        command.upgrade(config, '021')
        global_user_state.autodown_intent_table.create(engine, checkfirst=True)
        with engine.begin() as writer:
            writer.execute(global_user_state.autodown_intent_table.insert(),
                           dict(cluster_name='test', cluster_hash='hash',
                                generation=3, state='ARMED', idle_minutes=5,
                                to_down=1, execution_strategy='SERVER_ONLY',
                                created_at=1, updated_at=2))
        command.stamp(config, '022')
        migration_utils.safe_alembic_upgrade(
            engine, section, migration_utils.GLOBAL_USER_STATE_VERSION)

        columns = sqlalchemy.inspect(connection).get_columns('volumes')
        assert {'resize_status', 'resize_target_size', 'resize_message'} <= {
            col['name'] for col in columns
        }
        assert connection.execute(sqlalchemy.text(
            'SELECT generation FROM autodown_intents'
        )).scalar_one() == 3


def test_jobs_upgrade_replays_parent_links_and_keeps_exit_codes(tmp_path):
    """A fork database at revision 025 preserves existing job exit codes."""
    with sqlalchemy.create_engine(
            f'sqlite:///{tmp_path}/jobs.db').connect() as connection:
        engine = connection.engine
        section = migration_utils.SPOT_JOBS_DB_NAME
        config = migration_utils.get_alembic_config(engine, section)
        command.upgrade(config, '024')
        with engine.begin() as writer:
            if 'exit_codes' not in {
                    c['name']
                    for c in sqlalchemy.inspect(writer).get_columns('spot')
            }:
                writer.execute(
                    sqlalchemy.text('ALTER TABLE spot ADD COLUMN exit_codes JSON'))
            writer.execute(sqlalchemy.text(
                "INSERT INTO spot (job_name, exit_codes) VALUES ('train', '[143]')"))
        command.stamp(config, '025')
        migration_utils.safe_alembic_upgrade(
            engine, section, migration_utils.SPOT_JOBS_VERSION)

        inspector = sqlalchemy.inspect(connection)
        assert {'root_job_id', 'parent_job_id', 'parent_task_id'} <= {
            col['name'] for col in inspector.get_columns('job_info')
        }
        spot = sqlalchemy.Table('spot', sqlalchemy.MetaData(),
                                autoload_with=connection)
        assert connection.execute(sqlalchemy.select(
            spot.c.exit_codes).where(spot.c.job_name == 'train')).scalar_one() == [143]
