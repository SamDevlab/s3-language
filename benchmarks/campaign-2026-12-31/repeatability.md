# s3bench Repeatability Analysis

Kernel measurements use time per loop (`median_ns_per_loop`). Process measurements use the complete process time per sample, also represented canonically as `median_ns_per_loop` with `loops_per_sample == 1`.
Different measurement scopes must never be compared directly.

## Summary

- Benchmarks: 19
- Runs per key: 3
- Measurement keys: 108
- Stable: 53; usable: 20; unstable: 35
- O1 versus O0: 4 conclusive; 22 inconclusive

## Statistical limits

| Classification | Amplitude | Median CV |
| --- | ---: | ---: |
| STABLE | <= 10.0% | <= 10.0% |
| USABLE | <= 20.0% | <= 20.0% |
| UNSTABLE | otherwise | otherwise |

## Results by benchmark

| Benchmark | Implementation | Scope | Optimization | Median/loop ns | Amplitude % | Median CV % | Classification |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| compiler.end_to_end.v1 | python-reference | kernel | reference | 256879465.500000 | 2.577405 | 2.186231 | STABLE |
| frontend.candidate.invalid.v1 | python-reference | kernel | reference | 254559376.000000 | 5.151116 | 4.566931 | STABLE |
| frontend.candidate.valid.v1 | python-reference | kernel | reference | 249024706.000000 | 1.939373 | 5.442595 | STABLE |
| frontend.parser.invalid.v1 | python-reference | kernel | reference | 252665194.500000 | 1.211659 | 2.678511 | STABLE |
| frontend.parser.valid.v1 | python-reference | kernel | reference | 252618229.000000 | 4.535551 | 1.845307 | STABLE |
| frontend.tokenizer.valid.v1 | python-reference | kernel | reference | 251923447.500000 | 32.916518 | 2.009081 | UNSTABLE |
| runtime.aggregate.enum.match.v1 | s3 | kernel | O0 | 189629.753000 | 3.075876 | 3.356377 | STABLE |
| runtime.aggregate.enum.match.v1 | s3 | kernel | O1 | 178989.513750 | 36.871854 | 1.244983 | UNSTABLE |
| runtime.aggregate.enum.match.v1 | s3 | process | O0 | 224728.000000 | 37.365170 | 17.910776 | UNSTABLE |
| runtime.aggregate.enum.match.v1 | s3 | process | O1 | 226084.500000 | 47.856001 | 18.769599 | UNSTABLE |
| runtime.aggregate.record.return.v1 | s3 | kernel | O0 | 70669.707500 | 32.452126 | 1.920899 | UNSTABLE |
| runtime.aggregate.record.return.v1 | s3 | kernel | O1 | 71978.079000 | 1.131723 | 3.479820 | STABLE |
| runtime.aggregate.record.return.v1 | s3 | process | O0 | 234487.000000 | 12.187669 | 19.171122 | USABLE |
| runtime.aggregate.record.return.v1 | s3 | process | O1 | 160859.500000 | 31.381423 | 9.291413 | UNSTABLE |
| runtime.aggregate.sret.width3.v1 | s3 | kernel | O0 | 140456.433250 | 2.591647 | 1.385600 | STABLE |
| runtime.aggregate.sret.width3.v1 | s3 | kernel | O1 | 130895.850000 | 44.429813 | 2.845366 | UNSTABLE |
| runtime.aggregate.sret.width3.v1 | s3 | process | O0 | 256604.000000 | 34.228617 | 19.512081 | UNSTABLE |
| runtime.aggregate.sret.width3.v1 | s3 | process | O1 | 234629.000000 | 23.453196 | 15.844498 | UNSTABLE |
| runtime.array.copy.tryte.v1 | c | kernel | O0 | 23.793101 | 1.923837 | 7.952987 | STABLE |
| runtime.array.copy.tryte.v1 | c | kernel | O2 | 10.050266 | 1.668125 | 10.477260 | USABLE |
| runtime.array.copy.tryte.v1 | python-reference | kernel | reference | 251580152.500000 | 1.657587 | 0.999744 | STABLE |
| runtime.array.copy.tryte.v1 | rust | kernel | opt-level=0 | 43.997541 | 0.134501 | 0.624868 | STABLE |
| runtime.array.copy.tryte.v1 | rust | kernel | opt-level=2 | 2.138590 | 3.078079 | 3.327419 | STABLE |
| runtime.array.copy.tryte.v1 | s3 | kernel | O0 | 595239.546250 | 48.188393 | 0.869762 | UNSTABLE |
| runtime.array.copy.tryte.v1 | s3 | kernel | O1 | 612838.152500 | 45.838456 | 1.524434 | UNSTABLE |
| runtime.array.copy.tryte.v1 | s3 | process | O0 | 226683.000000 | 10.847527 | 14.151304 | USABLE |
| runtime.array.copy.tryte.v1 | s3 | process | O1 | 231301.500000 | 31.830965 | 12.564560 | UNSTABLE |
| runtime.array.sum.tryte.v1 | c | kernel | O0 | 15.666557 | 30.564523 | 9.167314 | UNSTABLE |
| runtime.array.sum.tryte.v1 | c | kernel | O2 | 8.438306 | 4.014271 | 4.009777 | STABLE |
| runtime.array.sum.tryte.v1 | python-reference | kernel | reference | 260383072.000000 | 6.779699 | 18.718587 | USABLE |
| runtime.array.sum.tryte.v1 | rust | kernel | opt-level=0 | 36.481021 | 25.582535 | 2.989225 | UNSTABLE |
| runtime.array.sum.tryte.v1 | rust | kernel | opt-level=2 | 2.210923 | 5.657750 | 13.552297 | USABLE |
| runtime.array.sum.tryte.v1 | s3 | kernel | O0 | 177507.303750 | 28.282770 | 4.547177 | UNSTABLE |
| runtime.array.sum.tryte.v1 | s3 | kernel | O1 | 139320.172250 | 6.983279 | 1.453957 | STABLE |
| runtime.array.sum.tryte.v1 | s3 | process | O0 | 171781.000000 | 23.526176 | 15.613727 | UNSTABLE |
| runtime.array.sum.tryte.v1 | s3 | process | O1 | 188908.500000 | 66.043349 | 24.021425 | UNSTABLE |
| runtime.call.chain.v1 | c | kernel | O0 | 16.748774 | 7.877866 | 1.262119 | STABLE |
| runtime.call.chain.v1 | c | kernel | O2 | 3.547295 | 10.423323 | 3.995103 | USABLE |
| runtime.call.chain.v1 | python-reference | kernel | reference | 258783331.500000 | 2.123381 | 12.705726 | USABLE |
| runtime.call.chain.v1 | rust | kernel | opt-level=0 | 24.502507 | 1.408184 | 3.944145 | STABLE |
| runtime.call.chain.v1 | rust | kernel | opt-level=2 | 2.335491 | 4.084902 | 12.005714 | USABLE |
| runtime.call.chain.v1 | s3 | kernel | O0 | 212131.835833 | 31.184617 | 10.746793 | UNSTABLE |
| runtime.call.chain.v1 | s3 | kernel | O1 | 306068.317500 | 35.021718 | 1.531781 | UNSTABLE |
| runtime.call.chain.v1 | s3 | process | O0 | 166469.000000 | 66.350492 | 20.042381 | UNSTABLE |
| runtime.call.chain.v1 | s3 | process | O1 | 166165.500000 | 33.406152 | 31.017163 | UNSTABLE |
| runtime.recursion.bounded.v1 | c | kernel | O0 | 265.529368 | 8.451185 | 0.868681 | STABLE |
| runtime.recursion.bounded.v1 | c | kernel | O2 | 135.858653 | 1.649600 | 1.621485 | STABLE |
| runtime.recursion.bounded.v1 | python-reference | kernel | reference | 256377740.000000 | 19.775051 | 10.487176 | USABLE |
| runtime.recursion.bounded.v1 | rust | kernel | opt-level=0 | 387.678842 | 0.686781 | 1.426502 | STABLE |
| runtime.recursion.bounded.v1 | rust | kernel | opt-level=2 | 214.205255 | 0.414014 | 0.845877 | STABLE |
| runtime.recursion.bounded.v1 | s3 | kernel | O0 | 6285197.225000 | 6.004283 | 9.724675 | STABLE |
| runtime.recursion.bounded.v1 | s3 | kernel | O1 | 5073475.062500 | 42.520265 | 2.988460 | UNSTABLE |
| runtime.recursion.bounded.v1 | s3 | process | O0 | 207407.000000 | 19.517904 | 26.432145 | UNSTABLE |
| runtime.recursion.bounded.v1 | s3 | process | O1 | 194296.000000 | 48.256783 | 17.040344 | UNSTABLE |
| runtime.scalar.accumulate.v1 | c | kernel | O0 | 3.665906 | 11.111470 | 3.590670 | USABLE |
| runtime.scalar.accumulate.v1 | c | kernel | O2 | 1.343179 | 1.468270 | 3.546801 | STABLE |
| runtime.scalar.accumulate.v1 | python-reference | kernel | reference | 254879148.000000 | 0.644125 | 5.956349 | STABLE |
| runtime.scalar.accumulate.v1 | rust | kernel | opt-level=0 | 13.057284 | 1.819142 | 11.738980 | USABLE |
| runtime.scalar.accumulate.v1 | rust | kernel | opt-level=2 | 2.221685 | 0.749904 | 8.117723 | STABLE |
| runtime.scalar.accumulate.v1 | s3 | kernel | O0 | 128462.222000 | 35.163599 | 5.188826 | UNSTABLE |
| runtime.scalar.accumulate.v1 | s3 | kernel | O1 | 130018.351000 | 43.666634 | 3.171019 | UNSTABLE |
| runtime.scalar.accumulate.v1 | s3 | process | O0 | 202940.500000 | 34.181201 | 14.134074 | UNSTABLE |
| runtime.scalar.accumulate.v1 | s3 | process | O1 | 206525.000000 | 31.187023 | 15.332620 | UNSTABLE |
| runtime.scalar.branch.v1 | c | kernel | O0 | 9.720161 | 0.531761 | 3.042571 | STABLE |
| runtime.scalar.branch.v1 | c | kernel | O2 | 2.418353 | 2.323400 | 5.218001 | STABLE |
| runtime.scalar.branch.v1 | python-reference | kernel | reference | 256781157.500000 | 4.095989 | 4.538880 | STABLE |
| runtime.scalar.branch.v1 | rust | kernel | opt-level=0 | 17.721202 | 4.380222 | 0.485988 | STABLE |
| runtime.scalar.branch.v1 | rust | kernel | opt-level=2 | 2.205646 | 4.461844 | 9.488581 | STABLE |
| runtime.scalar.branch.v1 | s3 | kernel | O0 | 279662.220000 | 2.838929 | 3.282730 | STABLE |
| runtime.scalar.branch.v1 | s3 | kernel | O1 | 272541.008750 | 6.071417 | 2.676604 | STABLE |
| runtime.scalar.branch.v1 | s3 | process | O0 | 225877.000000 | 25.126507 | 23.868030 | UNSTABLE |
| runtime.scalar.branch.v1 | s3 | process | O1 | 228270.500000 | 55.441461 | 25.113951 | UNSTABLE |
| runtime.text.scan.v1 | c | kernel | O0 | 65.847660 | 4.832579 | 10.323403 | USABLE |
| runtime.text.scan.v1 | c | kernel | O2 | 11.658884 | 6.952719 | 12.841130 | USABLE |
| runtime.text.scan.v1 | python-reference | kernel | reference | 257249958.500000 | 6.832437 | 13.668505 | USABLE |
| runtime.text.scan.v1 | rust | kernel | opt-level=0 | 182.774802 | 6.016989 | 15.875033 | USABLE |
| runtime.text.scan.v1 | rust | kernel | opt-level=2 | 13.266366 | 0.127654 | 7.407209 | STABLE |
| runtime.text.scan.v1 | s3 | kernel | O0 | 24174.635611 | 26.850417 | 2.436190 | UNSTABLE |
| runtime.text.scan.v1 | s3 | kernel | O1 | 18932.716700 | 4.005310 | 1.542960 | STABLE |
| runtime.text.scan.v1 | s3 | process | O0 | 243181.000000 | 65.393472 | 15.459349 | UNSTABLE |
| runtime.text.scan.v1 | s3 | process | O1 | 166961.500000 | 61.730399 | 28.289489 | UNSTABLE |
| science.similarity-distance.v1 | c | kernel | O0 | 117327.460750 | 4.235588 | 9.342454 | STABLE |
| science.similarity-distance.v1 | c | kernel | O2 | 32629.814000 | 3.099178 | 4.767108 | STABLE |
| science.similarity-distance.v1 | python-reference | kernel | reference | 2205844.320833 | 12.748822 | 6.316272 | USABLE |
| science.similarity-distance.v1 | rust | kernel | opt-level=0 | 661681.981667 | 6.848520 | 2.092081 | STABLE |
| science.similarity-distance.v1 | rust | kernel | opt-level=2 | 28407.950857 | 3.675153 | 1.935842 | STABLE |
| science.similarity-distance.v1 | s3 | kernel | O0 | 7486253059.000000 | 1.314817 | 9.519539 | STABLE |
| science.similarity-distance.v1 | s3 | kernel | O1 | 5059716124.000000 | 22.602991 | 16.081823 | UNSTABLE |
| science.similarity-distance.v1 | s3 | process | O0 | 1177613.000000 | 3.952784 | 5.988226 | STABLE |
| science.similarity-distance.v1 | s3 | process | O1 | 901645.500000 | 6.785150 | 6.988222 | STABLE |
| science.statistics-matrix.v1 | c | kernel | O0 | 196043.277000 | 0.504963 | 1.848405 | STABLE |
| science.statistics-matrix.v1 | c | kernel | O2 | 46117.238700 | 0.422045 | 0.646335 | STABLE |
| science.statistics-matrix.v1 | python-reference | kernel | reference | 1883076.189286 | 0.268457 | 2.043102 | STABLE |
| science.statistics-matrix.v1 | rust | kernel | opt-level=0 | 591142.306250 | 0.472949 | 0.721797 | STABLE |
| science.statistics-matrix.v1 | rust | kernel | opt-level=2 | 43419.273800 | 3.528407 | 2.361428 | STABLE |
| science.statistics-matrix.v1 | s3 | kernel | O0 | 10525401629.000000 | 16.488013 | 8.378787 | USABLE |
| science.statistics-matrix.v1 | s3 | kernel | O1 | 6865265012.500000 | 6.799260 | 17.320646 | USABLE |
| science.statistics-matrix.v1 | s3 | process | O0 | 1597902.500000 | 18.030950 | 3.330408 | USABLE |
| science.statistics-matrix.v1 | s3 | process | O1 | 1127860.500000 | 6.120970 | 8.191942 | STABLE |
| science.structural-comparison.v1 | c | kernel | O0 | 176495.982500 | 3.384514 | 0.931523 | STABLE |
| science.structural-comparison.v1 | c | kernel | O2 | 46992.501000 | 0.548726 | 0.629757 | STABLE |
| science.structural-comparison.v1 | python-reference | kernel | reference | 2179623.666667 | 10.793192 | 5.525522 | USABLE |
| science.structural-comparison.v1 | rust | kernel | opt-level=0 | 733884.438333 | 0.470920 | 2.483292 | STABLE |
| science.structural-comparison.v1 | rust | kernel | opt-level=2 | 44752.650200 | 3.648374 | 0.321291 | STABLE |
| science.structural-comparison.v1 | s3 | kernel | O0 | 8142472837.500000 | 9.394802 | 5.083640 | STABLE |
| science.structural-comparison.v1 | s3 | kernel | O1 | 5417477356.500000 | 4.958427 | 1.500839 | STABLE |
| science.structural-comparison.v1 | s3 | process | O0 | 1282683.000000 | 5.471071 | 6.318834 | STABLE |
| science.structural-comparison.v1 | s3 | process | O1 | 986478.500000 | 9.556518 | 33.784456 | UNSTABLE |

## Kernel

| Benchmark | Implementation | Scope | Optimization | Median/loop ns | Amplitude % | Median CV % | Classification |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| compiler.end_to_end.v1 | python-reference | kernel | reference | 256879465.500000 | 2.577405 | 2.186231 | STABLE |
| frontend.candidate.invalid.v1 | python-reference | kernel | reference | 254559376.000000 | 5.151116 | 4.566931 | STABLE |
| frontend.candidate.valid.v1 | python-reference | kernel | reference | 249024706.000000 | 1.939373 | 5.442595 | STABLE |
| frontend.parser.invalid.v1 | python-reference | kernel | reference | 252665194.500000 | 1.211659 | 2.678511 | STABLE |
| frontend.parser.valid.v1 | python-reference | kernel | reference | 252618229.000000 | 4.535551 | 1.845307 | STABLE |
| frontend.tokenizer.valid.v1 | python-reference | kernel | reference | 251923447.500000 | 32.916518 | 2.009081 | UNSTABLE |
| runtime.aggregate.enum.match.v1 | s3 | kernel | O0 | 189629.753000 | 3.075876 | 3.356377 | STABLE |
| runtime.aggregate.enum.match.v1 | s3 | kernel | O1 | 178989.513750 | 36.871854 | 1.244983 | UNSTABLE |
| runtime.aggregate.record.return.v1 | s3 | kernel | O0 | 70669.707500 | 32.452126 | 1.920899 | UNSTABLE |
| runtime.aggregate.record.return.v1 | s3 | kernel | O1 | 71978.079000 | 1.131723 | 3.479820 | STABLE |
| runtime.aggregate.sret.width3.v1 | s3 | kernel | O0 | 140456.433250 | 2.591647 | 1.385600 | STABLE |
| runtime.aggregate.sret.width3.v1 | s3 | kernel | O1 | 130895.850000 | 44.429813 | 2.845366 | UNSTABLE |
| runtime.array.copy.tryte.v1 | c | kernel | O0 | 23.793101 | 1.923837 | 7.952987 | STABLE |
| runtime.array.copy.tryte.v1 | c | kernel | O2 | 10.050266 | 1.668125 | 10.477260 | USABLE |
| runtime.array.copy.tryte.v1 | python-reference | kernel | reference | 251580152.500000 | 1.657587 | 0.999744 | STABLE |
| runtime.array.copy.tryte.v1 | rust | kernel | opt-level=0 | 43.997541 | 0.134501 | 0.624868 | STABLE |
| runtime.array.copy.tryte.v1 | rust | kernel | opt-level=2 | 2.138590 | 3.078079 | 3.327419 | STABLE |
| runtime.array.copy.tryte.v1 | s3 | kernel | O0 | 595239.546250 | 48.188393 | 0.869762 | UNSTABLE |
| runtime.array.copy.tryte.v1 | s3 | kernel | O1 | 612838.152500 | 45.838456 | 1.524434 | UNSTABLE |
| runtime.array.sum.tryte.v1 | c | kernel | O0 | 15.666557 | 30.564523 | 9.167314 | UNSTABLE |
| runtime.array.sum.tryte.v1 | c | kernel | O2 | 8.438306 | 4.014271 | 4.009777 | STABLE |
| runtime.array.sum.tryte.v1 | python-reference | kernel | reference | 260383072.000000 | 6.779699 | 18.718587 | USABLE |
| runtime.array.sum.tryte.v1 | rust | kernel | opt-level=0 | 36.481021 | 25.582535 | 2.989225 | UNSTABLE |
| runtime.array.sum.tryte.v1 | rust | kernel | opt-level=2 | 2.210923 | 5.657750 | 13.552297 | USABLE |
| runtime.array.sum.tryte.v1 | s3 | kernel | O0 | 177507.303750 | 28.282770 | 4.547177 | UNSTABLE |
| runtime.array.sum.tryte.v1 | s3 | kernel | O1 | 139320.172250 | 6.983279 | 1.453957 | STABLE |
| runtime.call.chain.v1 | c | kernel | O0 | 16.748774 | 7.877866 | 1.262119 | STABLE |
| runtime.call.chain.v1 | c | kernel | O2 | 3.547295 | 10.423323 | 3.995103 | USABLE |
| runtime.call.chain.v1 | python-reference | kernel | reference | 258783331.500000 | 2.123381 | 12.705726 | USABLE |
| runtime.call.chain.v1 | rust | kernel | opt-level=0 | 24.502507 | 1.408184 | 3.944145 | STABLE |
| runtime.call.chain.v1 | rust | kernel | opt-level=2 | 2.335491 | 4.084902 | 12.005714 | USABLE |
| runtime.call.chain.v1 | s3 | kernel | O0 | 212131.835833 | 31.184617 | 10.746793 | UNSTABLE |
| runtime.call.chain.v1 | s3 | kernel | O1 | 306068.317500 | 35.021718 | 1.531781 | UNSTABLE |
| runtime.recursion.bounded.v1 | c | kernel | O0 | 265.529368 | 8.451185 | 0.868681 | STABLE |
| runtime.recursion.bounded.v1 | c | kernel | O2 | 135.858653 | 1.649600 | 1.621485 | STABLE |
| runtime.recursion.bounded.v1 | python-reference | kernel | reference | 256377740.000000 | 19.775051 | 10.487176 | USABLE |
| runtime.recursion.bounded.v1 | rust | kernel | opt-level=0 | 387.678842 | 0.686781 | 1.426502 | STABLE |
| runtime.recursion.bounded.v1 | rust | kernel | opt-level=2 | 214.205255 | 0.414014 | 0.845877 | STABLE |
| runtime.recursion.bounded.v1 | s3 | kernel | O0 | 6285197.225000 | 6.004283 | 9.724675 | STABLE |
| runtime.recursion.bounded.v1 | s3 | kernel | O1 | 5073475.062500 | 42.520265 | 2.988460 | UNSTABLE |
| runtime.scalar.accumulate.v1 | c | kernel | O0 | 3.665906 | 11.111470 | 3.590670 | USABLE |
| runtime.scalar.accumulate.v1 | c | kernel | O2 | 1.343179 | 1.468270 | 3.546801 | STABLE |
| runtime.scalar.accumulate.v1 | python-reference | kernel | reference | 254879148.000000 | 0.644125 | 5.956349 | STABLE |
| runtime.scalar.accumulate.v1 | rust | kernel | opt-level=0 | 13.057284 | 1.819142 | 11.738980 | USABLE |
| runtime.scalar.accumulate.v1 | rust | kernel | opt-level=2 | 2.221685 | 0.749904 | 8.117723 | STABLE |
| runtime.scalar.accumulate.v1 | s3 | kernel | O0 | 128462.222000 | 35.163599 | 5.188826 | UNSTABLE |
| runtime.scalar.accumulate.v1 | s3 | kernel | O1 | 130018.351000 | 43.666634 | 3.171019 | UNSTABLE |
| runtime.scalar.branch.v1 | c | kernel | O0 | 9.720161 | 0.531761 | 3.042571 | STABLE |
| runtime.scalar.branch.v1 | c | kernel | O2 | 2.418353 | 2.323400 | 5.218001 | STABLE |
| runtime.scalar.branch.v1 | python-reference | kernel | reference | 256781157.500000 | 4.095989 | 4.538880 | STABLE |
| runtime.scalar.branch.v1 | rust | kernel | opt-level=0 | 17.721202 | 4.380222 | 0.485988 | STABLE |
| runtime.scalar.branch.v1 | rust | kernel | opt-level=2 | 2.205646 | 4.461844 | 9.488581 | STABLE |
| runtime.scalar.branch.v1 | s3 | kernel | O0 | 279662.220000 | 2.838929 | 3.282730 | STABLE |
| runtime.scalar.branch.v1 | s3 | kernel | O1 | 272541.008750 | 6.071417 | 2.676604 | STABLE |
| runtime.text.scan.v1 | c | kernel | O0 | 65.847660 | 4.832579 | 10.323403 | USABLE |
| runtime.text.scan.v1 | c | kernel | O2 | 11.658884 | 6.952719 | 12.841130 | USABLE |
| runtime.text.scan.v1 | python-reference | kernel | reference | 257249958.500000 | 6.832437 | 13.668505 | USABLE |
| runtime.text.scan.v1 | rust | kernel | opt-level=0 | 182.774802 | 6.016989 | 15.875033 | USABLE |
| runtime.text.scan.v1 | rust | kernel | opt-level=2 | 13.266366 | 0.127654 | 7.407209 | STABLE |
| runtime.text.scan.v1 | s3 | kernel | O0 | 24174.635611 | 26.850417 | 2.436190 | UNSTABLE |
| runtime.text.scan.v1 | s3 | kernel | O1 | 18932.716700 | 4.005310 | 1.542960 | STABLE |
| science.similarity-distance.v1 | c | kernel | O0 | 117327.460750 | 4.235588 | 9.342454 | STABLE |
| science.similarity-distance.v1 | c | kernel | O2 | 32629.814000 | 3.099178 | 4.767108 | STABLE |
| science.similarity-distance.v1 | python-reference | kernel | reference | 2205844.320833 | 12.748822 | 6.316272 | USABLE |
| science.similarity-distance.v1 | rust | kernel | opt-level=0 | 661681.981667 | 6.848520 | 2.092081 | STABLE |
| science.similarity-distance.v1 | rust | kernel | opt-level=2 | 28407.950857 | 3.675153 | 1.935842 | STABLE |
| science.similarity-distance.v1 | s3 | kernel | O0 | 7486253059.000000 | 1.314817 | 9.519539 | STABLE |
| science.similarity-distance.v1 | s3 | kernel | O1 | 5059716124.000000 | 22.602991 | 16.081823 | UNSTABLE |
| science.statistics-matrix.v1 | c | kernel | O0 | 196043.277000 | 0.504963 | 1.848405 | STABLE |
| science.statistics-matrix.v1 | c | kernel | O2 | 46117.238700 | 0.422045 | 0.646335 | STABLE |
| science.statistics-matrix.v1 | python-reference | kernel | reference | 1883076.189286 | 0.268457 | 2.043102 | STABLE |
| science.statistics-matrix.v1 | rust | kernel | opt-level=0 | 591142.306250 | 0.472949 | 0.721797 | STABLE |
| science.statistics-matrix.v1 | rust | kernel | opt-level=2 | 43419.273800 | 3.528407 | 2.361428 | STABLE |
| science.statistics-matrix.v1 | s3 | kernel | O0 | 10525401629.000000 | 16.488013 | 8.378787 | USABLE |
| science.statistics-matrix.v1 | s3 | kernel | O1 | 6865265012.500000 | 6.799260 | 17.320646 | USABLE |
| science.structural-comparison.v1 | c | kernel | O0 | 176495.982500 | 3.384514 | 0.931523 | STABLE |
| science.structural-comparison.v1 | c | kernel | O2 | 46992.501000 | 0.548726 | 0.629757 | STABLE |
| science.structural-comparison.v1 | python-reference | kernel | reference | 2179623.666667 | 10.793192 | 5.525522 | USABLE |
| science.structural-comparison.v1 | rust | kernel | opt-level=0 | 733884.438333 | 0.470920 | 2.483292 | STABLE |
| science.structural-comparison.v1 | rust | kernel | opt-level=2 | 44752.650200 | 3.648374 | 0.321291 | STABLE |
| science.structural-comparison.v1 | s3 | kernel | O0 | 8142472837.500000 | 9.394802 | 5.083640 | STABLE |
| science.structural-comparison.v1 | s3 | kernel | O1 | 5417477356.500000 | 4.958427 | 1.500839 | STABLE |

## Process

| Benchmark | Implementation | Scope | Optimization | Median/loop ns | Amplitude % | Median CV % | Classification |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| runtime.aggregate.enum.match.v1 | s3 | process | O0 | 224728.000000 | 37.365170 | 17.910776 | UNSTABLE |
| runtime.aggregate.enum.match.v1 | s3 | process | O1 | 226084.500000 | 47.856001 | 18.769599 | UNSTABLE |
| runtime.aggregate.record.return.v1 | s3 | process | O0 | 234487.000000 | 12.187669 | 19.171122 | USABLE |
| runtime.aggregate.record.return.v1 | s3 | process | O1 | 160859.500000 | 31.381423 | 9.291413 | UNSTABLE |
| runtime.aggregate.sret.width3.v1 | s3 | process | O0 | 256604.000000 | 34.228617 | 19.512081 | UNSTABLE |
| runtime.aggregate.sret.width3.v1 | s3 | process | O1 | 234629.000000 | 23.453196 | 15.844498 | UNSTABLE |
| runtime.array.copy.tryte.v1 | s3 | process | O0 | 226683.000000 | 10.847527 | 14.151304 | USABLE |
| runtime.array.copy.tryte.v1 | s3 | process | O1 | 231301.500000 | 31.830965 | 12.564560 | UNSTABLE |
| runtime.array.sum.tryte.v1 | s3 | process | O0 | 171781.000000 | 23.526176 | 15.613727 | UNSTABLE |
| runtime.array.sum.tryte.v1 | s3 | process | O1 | 188908.500000 | 66.043349 | 24.021425 | UNSTABLE |
| runtime.call.chain.v1 | s3 | process | O0 | 166469.000000 | 66.350492 | 20.042381 | UNSTABLE |
| runtime.call.chain.v1 | s3 | process | O1 | 166165.500000 | 33.406152 | 31.017163 | UNSTABLE |
| runtime.recursion.bounded.v1 | s3 | process | O0 | 207407.000000 | 19.517904 | 26.432145 | UNSTABLE |
| runtime.recursion.bounded.v1 | s3 | process | O1 | 194296.000000 | 48.256783 | 17.040344 | UNSTABLE |
| runtime.scalar.accumulate.v1 | s3 | process | O0 | 202940.500000 | 34.181201 | 14.134074 | UNSTABLE |
| runtime.scalar.accumulate.v1 | s3 | process | O1 | 206525.000000 | 31.187023 | 15.332620 | UNSTABLE |
| runtime.scalar.branch.v1 | s3 | process | O0 | 225877.000000 | 25.126507 | 23.868030 | UNSTABLE |
| runtime.scalar.branch.v1 | s3 | process | O1 | 228270.500000 | 55.441461 | 25.113951 | UNSTABLE |
| runtime.text.scan.v1 | s3 | process | O0 | 243181.000000 | 65.393472 | 15.459349 | UNSTABLE |
| runtime.text.scan.v1 | s3 | process | O1 | 166961.500000 | 61.730399 | 28.289489 | UNSTABLE |
| science.similarity-distance.v1 | s3 | process | O0 | 1177613.000000 | 3.952784 | 5.988226 | STABLE |
| science.similarity-distance.v1 | s3 | process | O1 | 901645.500000 | 6.785150 | 6.988222 | STABLE |
| science.statistics-matrix.v1 | s3 | process | O0 | 1597902.500000 | 18.030950 | 3.330408 | USABLE |
| science.statistics-matrix.v1 | s3 | process | O1 | 1127860.500000 | 6.120970 | 8.191942 | STABLE |
| science.structural-comparison.v1 | s3 | process | O0 | 1282683.000000 | 5.471071 | 6.318834 | STABLE |
| science.structural-comparison.v1 | s3 | process | O1 | 986478.500000 | 9.556518 | 33.784456 | UNSTABLE |

## O1 versus O0

| Benchmark | Scope | O0 ns/loop | O1 ns/loop | Ratio | Change % | Classification |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| runtime.aggregate.enum.match.v1 | kernel | 189629.753000 | 178989.513750 | 0.943889 | -5.611060 | INCONCLUSIVE |
| runtime.aggregate.enum.match.v1 | process | 224728.000000 | 226084.500000 | 1.006036 | 0.603619 | INCONCLUSIVE |
| runtime.aggregate.record.return.v1 | kernel | 70669.707500 | 71978.079000 | 1.018514 | 1.851389 | INCONCLUSIVE |
| runtime.aggregate.record.return.v1 | process | 234487.000000 | 160859.500000 | 0.686006 | -31.399395 | INCONCLUSIVE |
| runtime.aggregate.sret.width3.v1 | kernel | 140456.433250 | 130895.850000 | 0.931932 | -6.806796 | INCONCLUSIVE |
| runtime.aggregate.sret.width3.v1 | process | 256604.000000 | 234629.000000 | 0.914362 | -8.563779 | INCONCLUSIVE |
| runtime.array.copy.tryte.v1 | kernel | 595239.546250 | 612838.152500 | 1.029566 | 2.956559 | INCONCLUSIVE |
| runtime.array.copy.tryte.v1 | process | 226683.000000 | 231301.500000 | 1.020374 | 2.037427 | INCONCLUSIVE |
| runtime.array.sum.tryte.v1 | kernel | 177507.303750 | 139320.172250 | 0.784870 | -21.512992 | INCONCLUSIVE |
| runtime.array.sum.tryte.v1 | process | 171781.000000 | 188908.500000 | 1.099705 | 9.970544 | INCONCLUSIVE |
| runtime.call.chain.v1 | kernel | 212131.835833 | 306068.317500 | 1.442821 | 44.282124 | INCONCLUSIVE |
| runtime.call.chain.v1 | process | 166469.000000 | 166165.500000 | 0.998177 | -0.182316 | INCONCLUSIVE |
| runtime.recursion.bounded.v1 | kernel | 6285197.225000 | 5073475.062500 | 0.807210 | -19.278984 | INCONCLUSIVE |
| runtime.recursion.bounded.v1 | process | 207407.000000 | 194296.000000 | 0.936786 | -6.321387 | INCONCLUSIVE |
| runtime.scalar.accumulate.v1 | kernel | 128462.222000 | 130018.351000 | 1.012114 | 1.211351 | INCONCLUSIVE |
| runtime.scalar.accumulate.v1 | process | 202940.500000 | 206525.000000 | 1.017663 | 1.766281 | INCONCLUSIVE |
| runtime.scalar.branch.v1 | kernel | 279662.220000 | 272541.008750 | 0.974536 | -2.546362 | INCONCLUSIVE |
| runtime.scalar.branch.v1 | process | 225877.000000 | 228270.500000 | 1.010596 | 1.059648 | INCONCLUSIVE |
| runtime.text.scan.v1 | kernel | 24174.635611 | 18932.716700 | 0.783165 | -21.683549 | INCONCLUSIVE |
| runtime.text.scan.v1 | process | 243181.000000 | 166961.500000 | 0.686573 | -31.342704 | INCONCLUSIVE |
| science.similarity-distance.v1 | kernel | 7486253059.000000 | 5059716124.000000 | 0.675868 | -32.413237 | INCONCLUSIVE |
| science.similarity-distance.v1 | process | 1177613.000000 | 901645.500000 | 0.765655 | -23.434481 | CONCLUSIVE |
| science.statistics-matrix.v1 | kernel | 10525401629.000000 | 6865265012.500000 | 0.652257 | -34.774318 | CONCLUSIVE |
| science.statistics-matrix.v1 | process | 1597902.500000 | 1127860.500000 | 0.705838 | -29.416188 | CONCLUSIVE |
| science.structural-comparison.v1 | kernel | 8142472837.500000 | 5417477356.500000 | 0.665336 | -33.466436 | CONCLUSIVE |
| science.structural-comparison.v1 | process | 1282683.000000 | 986478.500000 | 0.769074 | -23.092572 | INCONCLUSIVE |

## Conclusive comparisons

| Benchmark | Scope | O0 ns/loop | O1 ns/loop | Ratio | Change % | Classification |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| science.similarity-distance.v1 | process | 1177613.000000 | 901645.500000 | 0.765655 | -23.434481 | CONCLUSIVE |
| science.statistics-matrix.v1 | kernel | 10525401629.000000 | 6865265012.500000 | 0.652257 | -34.774318 | CONCLUSIVE |
| science.statistics-matrix.v1 | process | 1597902.500000 | 1127860.500000 | 0.705838 | -29.416188 | CONCLUSIVE |
| science.structural-comparison.v1 | kernel | 8142472837.500000 | 5417477356.500000 | 0.665336 | -33.466436 | CONCLUSIVE |

## Inconclusive comparisons

| Benchmark | Scope | O0 ns/loop | O1 ns/loop | Ratio | Change % | Classification |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| runtime.aggregate.enum.match.v1 | kernel | 189629.753000 | 178989.513750 | 0.943889 | -5.611060 | INCONCLUSIVE |
| runtime.aggregate.enum.match.v1 | process | 224728.000000 | 226084.500000 | 1.006036 | 0.603619 | INCONCLUSIVE |
| runtime.aggregate.record.return.v1 | kernel | 70669.707500 | 71978.079000 | 1.018514 | 1.851389 | INCONCLUSIVE |
| runtime.aggregate.record.return.v1 | process | 234487.000000 | 160859.500000 | 0.686006 | -31.399395 | INCONCLUSIVE |
| runtime.aggregate.sret.width3.v1 | kernel | 140456.433250 | 130895.850000 | 0.931932 | -6.806796 | INCONCLUSIVE |
| runtime.aggregate.sret.width3.v1 | process | 256604.000000 | 234629.000000 | 0.914362 | -8.563779 | INCONCLUSIVE |
| runtime.array.copy.tryte.v1 | kernel | 595239.546250 | 612838.152500 | 1.029566 | 2.956559 | INCONCLUSIVE |
| runtime.array.copy.tryte.v1 | process | 226683.000000 | 231301.500000 | 1.020374 | 2.037427 | INCONCLUSIVE |
| runtime.array.sum.tryte.v1 | kernel | 177507.303750 | 139320.172250 | 0.784870 | -21.512992 | INCONCLUSIVE |
| runtime.array.sum.tryte.v1 | process | 171781.000000 | 188908.500000 | 1.099705 | 9.970544 | INCONCLUSIVE |
| runtime.call.chain.v1 | kernel | 212131.835833 | 306068.317500 | 1.442821 | 44.282124 | INCONCLUSIVE |
| runtime.call.chain.v1 | process | 166469.000000 | 166165.500000 | 0.998177 | -0.182316 | INCONCLUSIVE |
| runtime.recursion.bounded.v1 | kernel | 6285197.225000 | 5073475.062500 | 0.807210 | -19.278984 | INCONCLUSIVE |
| runtime.recursion.bounded.v1 | process | 207407.000000 | 194296.000000 | 0.936786 | -6.321387 | INCONCLUSIVE |
| runtime.scalar.accumulate.v1 | kernel | 128462.222000 | 130018.351000 | 1.012114 | 1.211351 | INCONCLUSIVE |
| runtime.scalar.accumulate.v1 | process | 202940.500000 | 206525.000000 | 1.017663 | 1.766281 | INCONCLUSIVE |
| runtime.scalar.branch.v1 | kernel | 279662.220000 | 272541.008750 | 0.974536 | -2.546362 | INCONCLUSIVE |
| runtime.scalar.branch.v1 | process | 225877.000000 | 228270.500000 | 1.010596 | 1.059648 | INCONCLUSIVE |
| runtime.text.scan.v1 | kernel | 24174.635611 | 18932.716700 | 0.783165 | -21.683549 | INCONCLUSIVE |
| runtime.text.scan.v1 | process | 243181.000000 | 166961.500000 | 0.686573 | -31.342704 | INCONCLUSIVE |
| science.similarity-distance.v1 | kernel | 7486253059.000000 | 5059716124.000000 | 0.675868 | -32.413237 | INCONCLUSIVE |
| science.structural-comparison.v1 | process | 1282683.000000 | 986478.500000 | 0.769074 | -23.092572 | INCONCLUSIVE |

## Unstable results

| Benchmark | Implementation | Scope | Optimization | Median/loop ns | Amplitude % | Median CV % | Classification |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| frontend.tokenizer.valid.v1 | python-reference | kernel | reference | 251923447.500000 | 32.916518 | 2.009081 | UNSTABLE |
| runtime.aggregate.enum.match.v1 | s3 | kernel | O1 | 178989.513750 | 36.871854 | 1.244983 | UNSTABLE |
| runtime.aggregate.enum.match.v1 | s3 | process | O0 | 224728.000000 | 37.365170 | 17.910776 | UNSTABLE |
| runtime.aggregate.enum.match.v1 | s3 | process | O1 | 226084.500000 | 47.856001 | 18.769599 | UNSTABLE |
| runtime.aggregate.record.return.v1 | s3 | kernel | O0 | 70669.707500 | 32.452126 | 1.920899 | UNSTABLE |
| runtime.aggregate.record.return.v1 | s3 | process | O1 | 160859.500000 | 31.381423 | 9.291413 | UNSTABLE |
| runtime.aggregate.sret.width3.v1 | s3 | kernel | O1 | 130895.850000 | 44.429813 | 2.845366 | UNSTABLE |
| runtime.aggregate.sret.width3.v1 | s3 | process | O0 | 256604.000000 | 34.228617 | 19.512081 | UNSTABLE |
| runtime.aggregate.sret.width3.v1 | s3 | process | O1 | 234629.000000 | 23.453196 | 15.844498 | UNSTABLE |
| runtime.array.copy.tryte.v1 | s3 | kernel | O0 | 595239.546250 | 48.188393 | 0.869762 | UNSTABLE |
| runtime.array.copy.tryte.v1 | s3 | kernel | O1 | 612838.152500 | 45.838456 | 1.524434 | UNSTABLE |
| runtime.array.copy.tryte.v1 | s3 | process | O1 | 231301.500000 | 31.830965 | 12.564560 | UNSTABLE |
| runtime.array.sum.tryte.v1 | c | kernel | O0 | 15.666557 | 30.564523 | 9.167314 | UNSTABLE |
| runtime.array.sum.tryte.v1 | rust | kernel | opt-level=0 | 36.481021 | 25.582535 | 2.989225 | UNSTABLE |
| runtime.array.sum.tryte.v1 | s3 | kernel | O0 | 177507.303750 | 28.282770 | 4.547177 | UNSTABLE |
| runtime.array.sum.tryte.v1 | s3 | process | O0 | 171781.000000 | 23.526176 | 15.613727 | UNSTABLE |
| runtime.array.sum.tryte.v1 | s3 | process | O1 | 188908.500000 | 66.043349 | 24.021425 | UNSTABLE |
| runtime.call.chain.v1 | s3 | kernel | O0 | 212131.835833 | 31.184617 | 10.746793 | UNSTABLE |
| runtime.call.chain.v1 | s3 | kernel | O1 | 306068.317500 | 35.021718 | 1.531781 | UNSTABLE |
| runtime.call.chain.v1 | s3 | process | O0 | 166469.000000 | 66.350492 | 20.042381 | UNSTABLE |
| runtime.call.chain.v1 | s3 | process | O1 | 166165.500000 | 33.406152 | 31.017163 | UNSTABLE |
| runtime.recursion.bounded.v1 | s3 | kernel | O1 | 5073475.062500 | 42.520265 | 2.988460 | UNSTABLE |
| runtime.recursion.bounded.v1 | s3 | process | O0 | 207407.000000 | 19.517904 | 26.432145 | UNSTABLE |
| runtime.recursion.bounded.v1 | s3 | process | O1 | 194296.000000 | 48.256783 | 17.040344 | UNSTABLE |
| runtime.scalar.accumulate.v1 | s3 | kernel | O0 | 128462.222000 | 35.163599 | 5.188826 | UNSTABLE |
| runtime.scalar.accumulate.v1 | s3 | kernel | O1 | 130018.351000 | 43.666634 | 3.171019 | UNSTABLE |
| runtime.scalar.accumulate.v1 | s3 | process | O0 | 202940.500000 | 34.181201 | 14.134074 | UNSTABLE |
| runtime.scalar.accumulate.v1 | s3 | process | O1 | 206525.000000 | 31.187023 | 15.332620 | UNSTABLE |
| runtime.scalar.branch.v1 | s3 | process | O0 | 225877.000000 | 25.126507 | 23.868030 | UNSTABLE |
| runtime.scalar.branch.v1 | s3 | process | O1 | 228270.500000 | 55.441461 | 25.113951 | UNSTABLE |
| runtime.text.scan.v1 | s3 | kernel | O0 | 24174.635611 | 26.850417 | 2.436190 | UNSTABLE |
| runtime.text.scan.v1 | s3 | process | O0 | 243181.000000 | 65.393472 | 15.459349 | UNSTABLE |
| runtime.text.scan.v1 | s3 | process | O1 | 166961.500000 | 61.730399 | 28.289489 | UNSTABLE |
| science.similarity-distance.v1 | s3 | kernel | O1 | 5059716124.000000 | 22.602991 | 16.081823 | UNSTABLE |
| science.structural-comparison.v1 | s3 | process | O1 | 986478.500000 | 9.556518 | 33.784456 | UNSTABLE |

## Methodological warnings

- Kernel statistics use median_ns_per_loop, never raw median_ns.
- Process statistics represent complete process time per sample, not kernel time.
- Inconclusive O1/O0 changes are not described as regressions or improvements.

