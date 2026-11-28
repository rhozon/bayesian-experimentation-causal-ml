-- Monthly growth accounting of paying users.
-- A user pays from their signup month for `months` consecutive months (no reactivation).
with active as (
    select u.user, m.month
    from users u, range(0, 24) as m(month)
    where u.months > 0 and m.month >= u.signup_month and m.month < u.signup_month + least(u.months, 13)
),
flags as (
    select a.month, a.user,
           exists (select 1 from active p where p.user = a.user and p.month = a.month - 1) as was_active
    from active a
),
by_month as (
    select month,
           count(*) as active,
           count(*) filter (where not was_active) as new,
           count(*) filter (where was_active) as retained
    from flags group by month
),
churn as (
    select a.month + 1 as month, count(*) as churned
    from active a
    where not exists (select 1 from active n where n.user = a.user and n.month = a.month + 1)
    group by 1
)
select b.month, b.active, b.new, b.retained, coalesce(c.churned, 0) as churned,
       case when coalesce(c.churned, 0) > 0 then b.new::double / c.churned end as quick_ratio
from by_month b left join churn c using (month)
where b.month < 12
order by b.month
