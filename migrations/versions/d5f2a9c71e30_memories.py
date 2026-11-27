"""memories: long-term memory across conversations; drop unused task_state columns

Revision ID: d5f2a9c71e30
Revises: c3e8a1f4b6d2
Create Date: 2026-11-27 20:40:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'd5f2a9c71e30'
down_revision: Union[str, Sequence[str], None] = 'c3e8a1f4b6d2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # 长期记忆：关于用户本人、跨对话都有效的信息，一条一行。全部放进每一轮的上下文（C 区），不检索。
    # 最多 10 条由程序保证（memory.py）；长度上限在这里再兜一层，程序出了错也写不进超长的内容
    op.execute("""
        CREATE TABLE memories (
            id BIGSERIAL PRIMARY KEY,
            content TEXT NOT NULL CHECK (char_length(content) BETWEEN 1 AND 100),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    # 第三周给任务状态预留的两列：任务状态的方案已经取消，从来没写入过
    op.execute("ALTER TABLE conversations DROP COLUMN task_state")
    op.execute("ALTER TABLE turns DROP COLUMN task_state")


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("ALTER TABLE turns ADD COLUMN task_state JSONB")
    op.execute("ALTER TABLE conversations ADD COLUMN task_state JSONB")
    op.execute("DROP TABLE memories")
