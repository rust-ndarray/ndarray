use ndarray::{arr1, ArcArray1, Array1};

fn assert_send<T: Send>(_: T) {}

// The auto trait check of a future erases the lifetimes of the types held across
// an await point, so these must not rely on two such lifetimes being equal.
// https://github.com/rust-ndarray/ndarray/issues/1617
#[test]
fn futures_holding_arrays_of_borrows_are_send()
{
    async fn pause() {}

    assert_send(async {
        let a: Array1<&'static str> = arr1(&["a"]);
        pause().await;
        drop(a);
    });
    assert_send(async {
        let a: ArcArray1<&'static str> = arr1(&["a"]).into_shared();
        pause().await;
        drop(a);
    });
    assert_send(async {
        let mut a: Array1<&'static str> = arr1(&["a"]);
        let view = a.view_mut();
        pause().await;
        let _ = view.len();
    });
    // Holding a reference across the await point needs `Sync`
    assert_send(async {
        let a: Array1<&'static str> = arr1(&["a"]);
        let r = &a;
        let view = a.view();
        pause().await;
        let _ = (r, view);
    });
}
