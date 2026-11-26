"""papers.html_url: add the version suffix

Revision ID: c3e8a1f4b6d2
Revises: b7c41d9e2a05
Create Date: 2026-11-26 11:20:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'c3e8a1f4b6d2'
down_revision: Union[str, Sequence[str], None] = 'b7c41d9e2a05'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # 加入版本管理（提交 b057960）之前入库的论文，html_url 没有版本号，如 https://arxiv.org/html/2305.06983。
    # 这种地址打开的永远是 arXiv 上的最新版本：论文更新后，历史引用的原文（快照）还是旧版本的，
    # 链接却跳到新版本，锚点可能对不上。这里按 pdf_url 里的版本号补上，如 .../2305.06983v2。
    # 这里假设 pdf_url 里的版本就是当时解析的版本：取元数据和下载 HTML 是在同一批操作里完成的，中间论文没有更新。
    # ar5iv 的地址不处理：ar5iv 每篇论文只有一个版本，地址里本来就没有版本号
    op.execute(r"""
        UPDATE papers
        SET html_url = html_url || substring(pdf_url from '(v[0-9]+)$')
        WHERE html_url LIKE 'https://arxiv.org/html/%'
          AND html_url !~ 'v[0-9]+$'
          AND pdf_url ~ 'v[0-9]+$'
    """)


def downgrade() -> None:
    """Downgrade schema."""
    # 补上的版本号是正确的数据，回退时不去掉
    pass
