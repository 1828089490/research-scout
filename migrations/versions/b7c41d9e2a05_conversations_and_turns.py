"""conversations and turns

Revision ID: b7c41d9e2a05
Revises: 92f470076503
Create Date: 2026-11-25 11:20:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'b7c41d9e2a05'
down_revision: Union[str, Sequence[str], None] = '92f470076503'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # 对话表：一个对话一行。id 用 UUID 而不是自增数字：它会出现在接口里，
    # 自增数字能被挨个猜出来（1、2、3……），UUID 猜不到（Onyx 的 chat_session 也用 UUID）
    op.execute("""
        CREATE TABLE conversations (
            id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            title TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            summary JSONB,
            summary_through_turn INTEGER NOT NULL DEFAULT 0,
            task_state JSONB
        )
    """)
    # search_memory 按日期查对话时用
    op.execute("CREATE INDEX conversations_updated_at ON conversations (updated_at)")

    # 轮次表：一轮一行，写入后不再修改
    op.execute("""
        CREATE TABLE turns (
            id BIGSERIAL PRIMARY KEY,
            conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            turn_index INTEGER NOT NULL CHECK (turn_index >= 1),
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            citations JSONB NOT NULL DEFAULT '{}',
            task_state JSONB,
            tokens INTEGER NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (conversation_id, turn_index)
        )
    """)


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("DROP TABLE turns")
    op.execute("DROP TABLE conversations")
