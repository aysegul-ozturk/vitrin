-- One typed row per review. Pulls fields out of the raw JSON and removes
-- exact duplicates on (user_id, parent_asin, ts_ms).
with source as (
    select * from {{ source('raw', 'reviews') }}
),

parsed as (
    select
        md5(user_id || '|' || parent_asin || '|' || ts_ms::text)        as review_id,
        user_id,
        parent_asin,
        payload ->> 'asin'                                              as asin,
        (payload ->> 'rating')::numeric(2, 1)                           as rating,
        nullif(trim(payload ->> 'title'), '')                           as review_title,
        nullif(trim(payload ->> 'text'), '')                            as review_text,
        coalesce((payload ->> 'helpful_vote')::int, 0)                  as helpful_vote,
        coalesce((payload ->> 'verified_purchase')::boolean, false)     as verified_purchase,
        ts_ms,
        (to_timestamp(ts_ms / 1000.0) at time zone 'UTC')               as reviewed_at
    from source
),

deduplicated as (
    select
        *,
        row_number() over (
            partition by user_id, parent_asin, ts_ms
            order by helpful_vote desc, asin
        ) as row_num
    from parsed
)

select
    review_id, user_id, parent_asin, asin, rating, review_title, review_text,
    helpful_vote, verified_purchase, ts_ms, reviewed_at
from deduplicated
where row_num = 1
