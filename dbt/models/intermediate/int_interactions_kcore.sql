-- User-product interactions after k-core filtering.
--
-- 1. Keep one interaction per (user, product): the earliest review.
-- 2. Drop reviews of products without metadata (they can't be served).
-- 3. Repeatedly drop users with < kcore_user_min interactions and products
--    with < kcore_item_min. Removing a product can push a user below the
--    threshold (and vice versa), so this runs until a pass removes nothing.
--
-- Step 3 is a recursive CTE: each pass (`pass_no`) receives the rows that
-- survived the previous pass, counts per user and per product, and keeps
-- the rows that still meet both thresholds. A pass returns rows only if it
-- removed something; when nothing is removed it returns no rows and the
-- recursion stops. The last pass is then the stable result.

with recursive first_interaction as (
    select distinct on (r.user_id, r.parent_asin)
        r.user_id,
        r.parent_asin,
        r.rating,
        r.reviewed_at as interacted_at
    from {{ ref('stg_reviews') }} as r
    inner join {{ ref('stg_products') }} as p using (parent_asin)
    order by r.user_id, r.parent_asin, r.reviewed_at
),

passes (user_id, parent_asin, rating, interacted_at, pass_no) as (
    select user_id, parent_asin, rating, interacted_at, 0
    from first_interaction

    union all

    select user_id, parent_asin, rating, interacted_at, pass_no + 1
    from (
        select *, bool_or(not meets_threshold) over () as removed_something
        from (
            select
                *,
                count(*) over (partition by user_id)     >= {{ var('kcore_user_min') }}
                and count(*) over (partition by parent_asin) >= {{ var('kcore_item_min') }}
                    as meets_threshold
            from passes
        ) as counted
    ) as checked
    where meets_threshold and removed_something
),

last_pass as (
    select * from passes
    where pass_no = (select max(pass_no) from passes)
),

-- If the last pass removed everything, the recursion stops one step early;
-- re-checking the thresholds here returns the correct (empty) result.
final as (
    select *,
        count(*) over (partition by user_id)     >= {{ var('kcore_user_min') }}
        and count(*) over (partition by parent_asin) >= {{ var('kcore_item_min') }}
            as meets_threshold
    from last_pass
)

select user_id, parent_asin, rating, interacted_at, pass_no as kcore_passes
from final
where meets_threshold
