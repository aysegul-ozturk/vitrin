-- User-product interactions after k-core filtering.
--
-- 1. Keep one interaction per (user, product): the earliest review.
-- 2. Drop reviews of products without metadata (they can't be served).
-- 3. Repeatedly drop users with < kcore_user_min interactions and products
--    with < kcore_item_min. Removing a product can push a user below the
--    threshold (and vice versa), so one pass is not enough. SQL has no
--    loop, so Jinja unrolls a fixed number of passes; the singular test
--    assert_kcore_holds fails if that number was too small.
{%- set n_passes = var('kcore_iterations') %}

with first_interaction as (
    select distinct on (r.user_id, r.parent_asin)
        r.user_id,
        r.parent_asin,
        r.rating,
        r.reviewed_at as interacted_at
    from {{ ref('stg_reviews') }} as r
    inner join {{ ref('stg_products') }} as p using (parent_asin)
    order by r.user_id, r.parent_asin, r.reviewed_at
),

pass_0 as (
    select * from first_interaction
)

{%- for i in range(1, n_passes + 1) %},

pass_{{ i }} as (
    select prev.*
    from pass_{{ i - 1 }} as prev
    where prev.user_id in (
            select user_id from pass_{{ i - 1 }}
            group by user_id having count(*) >= {{ var('kcore_user_min') }}
        )
      and prev.parent_asin in (
            select parent_asin from pass_{{ i - 1 }}
            group by parent_asin having count(*) >= {{ var('kcore_item_min') }}
        )
)
{%- endfor %}

select * from pass_{{ n_passes }}
