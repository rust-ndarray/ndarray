use ndarray::arr2;

#[test]
fn test_clone_from()
{
    let a = arr2(&[[1, 2, 3], [4, 5, 6], [7, 8, 9]]);
    let b = arr2(&[[7, 7, 7]]);
    let mut c = b.clone();
    c.clone_from(&a);
    assert_eq!(a, c);

    let mut bv = b.view();
    bv.clone_from(&a.view());
    assert_eq!(&a, &bv);
}

#[cfg(feature = "std")]
mod unwind_tests
{
    use ndarray::Array1;
    use std::cell::Cell;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[derive(Debug, PartialEq, Eq)]
    struct Item(u32);

    thread_local! {
        static CLONE_PANIC_AT: Cell<Option<usize>> = const { Cell::new(None) };
        static CLONE_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    impl Clone for Item
    {
        fn clone(&self) -> Self
        {
            let call = CLONE_CALLS.with(|c| {
                let n = c.get();
                c.set(n + 1);
                n
            });
            if CLONE_PANIC_AT.with(Cell::get) == Some(call) {
                panic!("boom on clone {call}");
            }
            Item(self.0)
        }
    }

    fn with_panic_at<F: FnOnce()>(at: usize, f: F)
    {
        CLONE_CALLS.with(|c| c.set(0));
        CLONE_PANIC_AT.with(|c| c.set(Some(at)));
        let res = catch_unwind(AssertUnwindSafe(f));
        CLONE_PANIC_AT.with(|c| c.set(None));
        assert!(res.is_err(), "expected panic at clone call {at}");
    }

    #[test]
    fn clone_from_panic_same_len_no_uaf()
    {
        let mut a = Array1::from(vec![Item(1)]);
        let b = Array1::from(vec![Item(2)]);
        with_panic_at(0, || a.clone_from(&b));
        assert_eq!(a.len(), 1);
        assert_eq!(a[0].0, 1);
    }

    #[test]
    fn clone_from_panic_growing_and_shrinking_no_uaf()
    {
        // Growing past capacity leaves `self` completely intact.
        let mut a = Array1::from(vec![Item(1)]);
        let b = Array1::from((10..18).map(Item).collect::<Vec<_>>());
        with_panic_at(2, || a.clone_from(&b));
        assert_eq!(a.len(), 1);
        assert_eq!(a[0].0, 1);

        // Growing within existing capacity keeps the buffer valid and readable.
        let mut v = Vec::with_capacity(8);
        v.push(Item(1));
        v.push(Item(2));
        let mut a = Array1::from(v);
        let b = Array1::from((20..25).map(Item).collect::<Vec<_>>());
        with_panic_at(3, || a.clone_from(&b));
        assert!(a.len() >= 2 && a.len() <= 5);
        let _ = a[0].0;
        let _ = a[1].0;

        // Shrinking clones before truncating, so a panic preserves all elements.
        let mut a = Array1::from((1..5).map(Item).collect::<Vec<_>>());
        let b = Array1::from(vec![Item(90), Item(91)]);
        with_panic_at(1, || a.clone_from(&b));
        assert_eq!(a.len(), 4);
        let _ = a[0].0;
        let _ = a[1].0;
        assert_eq!(a[2].0, 3);
        assert_eq!(a[3].0, 4);
    }
}
