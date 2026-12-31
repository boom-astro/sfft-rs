/// Defines functions that run as built for processors with AVX2 where this is
/// one. What they call must be inlined for that to make a difference.
macro_rules! with_avx2 {
    ($(
        $(#[$note:meta])*
        $public:vis fn $name:ident $([$($generic:tt)*])? ($($arg:ident: $type:ty),* $(,)?) $(-> $out:ty)? $body:block
    )*) => {$(
        $(#[$note])*
        $public fn $name $(<$($generic)*>)? ($($arg: $type),*) $(-> $out)? {
            #[inline(always)]
            fn narrow $(<$($generic)*>)? ($($arg: $type),*) $(-> $out)? $body

            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                #[target_feature(enable = "avx2,fma")]
                fn wide $(<$($generic)*>)? ($($arg: $type),*) $(-> $out)? {
                    narrow($($arg),*)
                }
                // SAFETY: the processor has these instructions.
                return unsafe { wide($($arg),*) };
            }
            narrow($($arg),*)
        }
    )*};
}
pub(crate) use with_avx2;
