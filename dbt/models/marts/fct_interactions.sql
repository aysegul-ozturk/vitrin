-- Model-ready interactions with a global time split.
-- user_has_train_history marks users that exist in train, so evaluation
-- can report warm users and cold-start users separately.
with interactions as (
    select * from {{ ref('int_interactions_kcore') }}
),

split as (
    select
        md5(user_id || '|' || parent_asin) as interaction_id,
        user_id,
        parent_asin,
        rating,
        interacted_at,
        case
            when interacted_at < '{{ var("val_start") }}'::timestamp  then 'train'
            when interacted_at < '{{ var("test_start") }}'::timestamp then 'val'
            else 'test'
        end as split
    from interactions
)

select
    *,
    bool_or(split = 'train') over (partition by user_id) as user_has_train_history
from split
