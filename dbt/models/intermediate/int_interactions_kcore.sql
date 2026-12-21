-- First interactions filtered to a k-core: every user has at least
-- kcore_user_min interactions and every product at least kcore_item_min.
--
-- The table starts as a copy of int_first_interactions; the post-hook then
-- deletes users and products below threshold, pass after pass, until a
-- pass deletes nothing (see macros/kcore_prune.sql). Removing a product can
-- push a user below the threshold and vice versa, so one pass is not enough.
{{ config(
    post_hook="{{ kcore_prune(this, var('kcore_user_min'), var('kcore_item_min')) }}"
) }}

select * from {{ ref('int_first_interactions') }}
