-- Ratings must be between 1 and 5.
select review_id, rating
from {{ ref('stg_reviews') }}
where rating is null or rating < 1 or rating > 5
