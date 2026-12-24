-- One typed row per product. Defensive casts: in the raw JSON, numeric
-- fields can be null or non-numeric strings, and lists can be missing.
with source as (
    select * from {{ source('raw', 'products') }}
),

typed as (
    select
        parent_asin,
        nullif(trim(payload ->> 'title'), '')               as title,
        payload ->> 'main_category'                         as main_category,
        nullif(trim(payload ->> 'store'), '')               as store,
        case when jsonb_typeof(payload -> 'price') = 'number'
             then (payload ->> 'price')::numeric(10, 2) end as price,
        case when jsonb_typeof(payload -> 'average_rating') = 'number'
             then (payload ->> 'average_rating')::numeric(3, 2) end as average_rating,
        case when jsonb_typeof(payload -> 'rating_number') = 'number'
             then (payload ->> 'rating_number')::int end    as rating_number,
        case when jsonb_typeof(payload -> 'features') = 'array'
             then payload -> 'features' else '[]'::jsonb end as features,
        case when jsonb_typeof(payload -> 'description') = 'array'
             then payload -> 'description' else '[]'::jsonb end as description,
        case when jsonb_typeof(payload -> 'images') = 'array'
             then payload -> 'images' else '[]'::jsonb end  as images,
        case when jsonb_typeof(payload -> 'categories') = 'array'
             then payload -> 'categories' else '[]'::jsonb end as categories
    from source
)

select
    parent_asin,
    title,
    main_category,
    store,
    price,
    average_rating,
    rating_number,
    nullif((select string_agg(f, ' ') from jsonb_array_elements_text(features) as f), '')    as features_text,
    nullif((select string_agg(d, ' ') from jsonb_array_elements_text(description) as d), '') as description_text,
    -- Prefer the image marked MAIN, then the first one; prefer hi_res over large.
    (
        select coalesce(img ->> 'hi_res', img ->> 'large')
        from jsonb_array_elements(images) with ordinality as t(img, pos)
        order by (img ->> 'variant' = 'MAIN') desc nulls last, pos
        limit 1
    )                                                       as image_url,
    -- Same image, ~500px "large" variant: enough for CLIP (224px) and a
    -- fraction of the download size of hi_res.
    (
        select coalesce(img ->> 'large', img ->> 'hi_res')
        from jsonb_array_elements(images) with ordinality as t(img, pos)
        order by (img ->> 'variant' = 'MAIN') desc nulls last, pos
        limit 1
    )                                                       as image_url_large,
    jsonb_array_length(images)                              as n_images,
    -- categories look like ["Video Games", "PlayStation 4", "Accessories", ...];
    -- the second level is the platform family, used for user-platform affinity
    nullif(categories ->> 1, '')                            as category_l2,
    nullif((select string_agg(c, ' > ') from jsonb_array_elements_text(categories) as c), '') as category_path
from typed
