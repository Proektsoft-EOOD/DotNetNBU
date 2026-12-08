using System;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Matmul
{
    // Dense product of jagged matrices, blocked as in GotoBLAS/BLIS. For each block of
    // columns and of k, B is packed into strips of NR columns ([strip][k][NR]), shared
    // by all threads. The threads take blocks of rows of A, pack each into panels of MR
    // rows ([panel][k][MR]) and run an MR x NR register kernel over the strips, a few
    // strips at a time. The panel being used stays in L1, the block of A and the few
    // strips in L2 and the packed B in L3, and every load in the kernel is unit stride. The operands are packed straight from
    // their rows, with zeros at the edges, and the kernel stores its tile straight
    // into the rows of the result, so nothing is copied twice. Where a single block
    // of k covers A, its rows are not packed either, but read in place.
    public static class MatmulBlocked
    {
        // Kernel shape: 8x16 with AVX-512 (16 zmm accumulators), 6x8 with AVX2 (12 of
        // the 16 ymm registers), 2x8 for the portable Vector128 kernel (8 accumulators)
        private static readonly int MR = Avx512F.IsSupported ? 8 : Fma.IsSupported ? 6 : 2;
        private static readonly int NR = Avx512F.IsSupported ? 16 : 8;
        //Largest depth of a block: a strip of B is KC x NR (32 KB with AVX-512, 16 KB
        //with AVX2) and a panel of A, which stays in L1, KC x MR (16 KB, 12 KB).
        //128-512 were within noise of each other.
        private const int KC = 256;
        //Rows of A per block, a multiple of MR: a block of A is MC x KC (128 KB with
        //AVX-512, 147 KB with AVX2) and stays in L2, even where L2 is 256 KB. Smaller
        //blocks balanced the threads better than 96-192.
        private static readonly int MC = MR == 6 ? 72 : 64;
        //Values of B per block: 8 MB, the L3 of a laptop. A quarter of it was slower.
        private const int BBlock = 1 << 20;
        //Strips that a panel of A runs across before the next panel (64 KB with AVX2,
        //in L2 next to the block of A). Strip by strip, each tile was stored into six
        //other rows of C, which the hardware does not prefetch: 4% slower at n = 4000
        //(i9-10885H, 16 threads), and 6% on one core. 16 strips no longer fit in L2.
        //Up to n = 1500 the two were within noise of each other.
        private const int StripBlock = 4;
        //The strips are a cache line longer than KC x NR. Otherwise they are a multiple
        //of 4 KB apart and the rows that PackB writes to all of them fall in one cache set.
        private const int StripPad = 8;
        //Rows of B that a thread packs at a time
        private const int PackRows = 16;
        //Multiply-adds below which the product runs on one thread. A second core has to
        //fetch the operands from the cache of the first, line by line, which costs as
        //much as a product of n = 100. In a loop of products, where the threads are
        //awake, more threads were faster from n = 64, but after 2 ms of other work only
        //from n = 175: at 160 they are 15% slower then and 47% faster in a loop.
        private const long ParallelWork = 160 * 160 * 160;

        [ThreadStatic] private static double[] t_buffer;
        [ThreadStatic] private static int t_bufferOffset;
        private static PinnedBuffer s_packedB;

        //Pinned, so that it can start on a cache line
        private sealed class PinnedBuffer
        {
            internal readonly double[] Array;
            internal readonly int Offset;
            internal int Size => Array.Length - 8;

            internal PinnedBuffer(int size)
            {
                Array = GC.AllocateUninitializedArray<double>(size + 8, true);
                Offset = AlignedOffset(Array);
            }
        }

        //What a kernel works on: the MR rows of A that it reads and the MR rows of C
        //that it writes. The values of a row of A are AK apart: a packed panel holds
        //its rows interleaved (AK = MR), a row read in place is contiguous (AK = 1).
        //The tile of C starts at column J of its rows and is stored there, or added for
        //the blocks of k after the first. For a tile on the bottom or the right edge of
        //C the rows are those of a buffer, from which WriteEdge takes the part inside C.
        private ref struct Tile
        {
            internal ref double A0;
            internal ref double A1;
            internal ref double A2;
            internal ref double A3;
            internal ref double A4;
            internal ref double A5;
            internal ref double A6;
            internal ref double A7;
            internal ref double C0;
            internal ref double C1;
            internal ref double C2;
            internal ref double C3;
            internal ref double C4;
            internal ref double C5;
            internal ref double C6;
            internal ref double C7;
            internal nint AK;
            internal nint J;
            internal bool Add;
        }

        //C (m x n) = A (m x k) * B (k x n)
        public static double[][] Multiply(double[][] A, double[][] B)
        {
            ArgumentNullException.ThrowIfNull(A);
            ArgumentNullException.ThrowIfNull(B);
            int m = A.Length, k = B.Length, n = k > 0 ? B[0].Length : 0;
            //The kernels read the rows without bounds checks, so they must all fit
            for (int i = 0; i < m; ++i)
                if (A[i].Length != k)
                    throw new ArgumentException($"Every row of A must have {k} values, as many as the rows of B.", nameof(A));

            for (int i = 0; i < k; ++i)
                if (B[i].Length != n)
                    throw new ArgumentException($"Every row of B must have {n} values.", nameof(B));

            //Every value of C is stored by the product, unless there is nothing to add
            var C = new double[m][];
            for (int i = 0; i < m; ++i)
                C[i] = k > 0 ? GC.AllocateUninitializedArray<double>(n) : new double[n];

            if (m > 0 && n > 0 && k > 0)
            {
                var strips = (n + NR - 1) / NR;
                var parallel = (long)m * n * k >= ParallelWork;
                //MultiplySmall packs B at once, so not a B that is larger than a block
                if (!parallel && k <= KC && (long)k * strips * NR <= BBlock)
                    MultiplySmall(A, B, C, m, n, k, strips);
                else
                    new Product(A, B, C, m, n, k, strips, parallel).Multiply(parallel);
            }
            return C;
        }

        private static int RoundUp(int n, int m) => (n + m - 1) / m * m;

        private static int AlignedOffset(double[] buffer)
        {
            var handle = GCHandle.Alloc(buffer, GCHandleType.Pinned);
            var address = handle.AddrOfPinnedObject();
            handle.Free();
            return (int)(-address & 63) / sizeof(double);
        }

        //A product that is too large for MultiplySmall. It is a sequence of steps, one
        //for each block of columns and of k: B is packed, and then the blocks of rows
        //of A are multiplied by it. Every thread that arrives runs through the steps
        //and takes the next piece of the work of each from a counter, so the calling
        //thread starts at once and the others join in as the pool wakes them up. One
        //Parallel.For to pack and another to multiply in every step cost 6-12 us each,
        //and 50-80 us when the threads were asleep: the first packing at n = 200 took
        //100 us for a third of a megabyte.
        private sealed class Product
        {
            private readonly double[][] _a, _b, _c;
            private readonly int _M, _N, _K, _strips;
            //Blocks of k, of the same size: 300 is 150 + 150, not 256 + 44
            private readonly int _kc, _kBlocks;
            //Blocks of strips, whose packed B stays in L3
            private readonly int _ncStrips;
            //Blocks of rows of A, each split into groups of strips when there are
            //fewer blocks than processors
            private readonly int _mc, _mBlocks, _nGroups;
            private readonly PinnedBuffer _bBuffer;
            private readonly double[] _packedB;
            private readonly int _bOffset;
            //For each step: the next chunk of B to pack and the chunks packed, the
            //next task and the tasks done, in a cache line of their own
            private readonly int[] _state;
            private readonly int _steps;
            private volatile bool _failed;

            internal Product(double[][] a, double[][] b, double[][] c, int M, int N, int K, int strips, bool parallel)
            {
                _a = a; _b = b; _c = c;
                _M = M; _N = N; _K = K; _strips = strips;
                _kBlocks = (K + KC - 1) / KC;
                _kc = (K + _kBlocks - 1) / _kBlocks;
                _ncStrips = Math.Clamp(BBlock / (_kc * NR), 1, strips);
                _mc = MC;
                var nGroups = 1;
                if (parallel)
                {
                    //At least two tasks per processor, so that the threads that come
                    //late still find work and none waits long for the last task
                    var processors = Environment.ProcessorCount;
                    var tasks = 2 * processors;
                    _mc = Math.Clamp(RoundUp((M + tasks - 1) / tasks, MR), MR, MC);
                    var mBlocks = (M + _mc - 1) / _mc;
                    if (mBlocks < processors)
                        nGroups = (tasks + mBlocks - 1) / mBlocks;
                }
                _mBlocks = (M + _mc - 1) / _mc;
                _nGroups = nGroups;
                _steps = (strips + _ncStrips - 1) / _ncStrips * _kBlocks;
                _state = new int[_steps * 16];
                _bBuffer = RentPackedB(_ncStrips * (_kc * NR + StripPad));
                _packedB = _bBuffer.Array;
                _bOffset = _bBuffer.Offset;
            }

            internal void Multiply(bool parallel)
            {
                if (parallel)
                    Parallel.For(0, Environment.ProcessorCount, _ => Run());
                else
                    Run();

                ReturnPackedB(_bBuffer);
            }

            private void Run()
            {
                try
                {
                    var buffer = ThreadBuffer(out var offset);
                    for (int step = 0; step < _steps; ++step)
                    {
                        var jb = step / _kBlocks;
                        var js = jb * _ncStrips;
                        var ns = Math.Min(_ncStrips, _strips - js);
                        var j0 = js * NR;
                        var pc = (step - jb * _kBlocks) * _kc;
                        var kc = Math.Min(_kc, _K - pc);
                        var stride = kc * NR + StripPad;
                        ref int state = ref _state[step * 16];
                        //A few rows of B at a time, read in order
                        var chunks = (kc + PackRows - 1) / PackRows;
                        for (int chunk; (chunk = Interlocked.Increment(ref state) - 1) < chunks;)
                        {
                            var k0 = chunk * PackRows;
                            PackB(_b, pc, k0, Math.Min(k0 + PackRows, kc), j0, ns, _N, _packedB, _bOffset, stride);
                            Interlocked.Increment(ref Unsafe.Add(ref state, 1));
                        }
                        if (!Wait(ref Unsafe.Add(ref state, 1), chunks))
                            return;

                        var groups = Math.Min(_nGroups, ns);
                        var tasks = _mBlocks * groups;
                        for (int t; (t = Interlocked.Increment(ref Unsafe.Add(ref state, 2)) - 1) < tasks;)
                        {
                            MultiplyBlock(t / groups, t % groups, groups, js, ns, pc, kc, stride, buffer, offset);
                            Interlocked.Increment(ref Unsafe.Add(ref state, 3));
                        }
                        //The next step packs over this B and adds to this C
                        if (!Wait(ref Unsafe.Add(ref state, 3), tasks))
                            return;
                    }
                }
                catch
                {
                    //The other threads stop waiting for the work that this one took
                    _failed = true;
                    throw;
                }
            }

            //Waits for the threads that are still working on a part of a step, unless
            //one has failed. Never sleeps: what is left is a part of one chunk or task.
            private bool Wait(ref int done, int count)
            {
                var spin = new SpinWait();
                while (Volatile.Read(ref done) < count)
                {
                    if (_failed)
                        return false;

                    spin.SpinOnce(-1);
                }
                return true;
            }

            //Rows ib * mc to ib * mc + mc - 1 of A times the strips of group g
            private void MultiplyBlock(int ib, int g, int groups, int js, int ns, int pc, int kc, int stride, double[] buffer, int offset)
            {
                var a = _a;
                var c = _c;
                var i0 = ib * _mc;
                var rows = Math.Min(_mc, _M - i0);
                ref double pa = ref buffer[offset];
                ref double edge = ref buffer[offset + MC * KC];
                //With a single block of k, the rows of A are read in place, as in
                //MultiplySmall
                var inPlace = _kBlocks == 1;
                var tile = new Tile { AK = inPlace ? 1 : MR };
                if (!inPlace)
                    PackA(a, i0, rows, pc, kc, ref pa);

                //The first block of k stores the tiles, the next ones add to them
                var add = pc > 0;
                //Each panel of A runs across a block of strips, so the tiles that follow
                //each other lie along the same rows of C
                for (int sb = g * ns / groups, sLast = (g + 1) * ns / groups; sb < sLast; sb += StripBlock)
                {
                    var sbLast = Math.Min(sb + StripBlock, sLast);
                    for (int ir = 0; ir < rows; ir += MR)
                    {
                        if (!inPlace)
                            SetPackedA(ref tile, ref Unsafe.Add(ref pa, ir * kc));
                        else if (rows - ir >= MR)
                            SetStoredA(ref tile, a, i0 + ir);
                        else
                            SetA(ref tile, a, i0 + ir, rows - ir);

                        for (int s = sb; s < sbLast; ++s)
                        {
                            ref double pb = ref _packedB[_bOffset + s * stride];
                            var j = (js + s) * NR;
                            var cols = Math.Min(NR, _N - j);
                            var inside = cols == NR && rows - ir >= MR;
                            if (inside)
                            {
                                SetC(ref tile, c, i0 + ir);
                                tile.J = j;
                                tile.Add = add;
                            }
                            else
                                SetEdge(ref tile, ref edge);

                            Kernel(ref tile, ref pb, kc);
                            if (!inside)
                                WriteEdge(ref edge, c, i0 + ir, j, Math.Min(MR, rows - ir), cols, add);
                        }
                    }
                }
            }
        }

        //A small product, whose operands stay in L1 and L2 anyway. B is packed, but the
        //kernel reads the rows of A in place: packing them took half of the time at
        //n = 64. Panel by panel, so that the rows of A and C are looked up once each.
        private static void MultiplySmall(double[][] a, double[][] b, double[][] c, int M, int N, int K, int strips)
        {
            var stride = K * NR + StripPad;
            var bBuffer = RentPackedB(strips * stride);
            PackB(b, 0, 0, K, 0, strips, N, bBuffer.Array, bBuffer.Offset, stride);

            ref double packedB = ref bBuffer.Array[bBuffer.Offset];
            var buffer = ThreadBuffer(out var offset);
            ref double edge = ref buffer[offset + MC * KC];
            var tile = new Tile { AK = 1 };
            for (int i = 0; i < M; i += MR)
            {
                var rows = Math.Min(MR, M - i);
                SetA(ref tile, a, i, rows);
                if (rows == MR)
                    SetC(ref tile, c, i);
                else
                    SetEdge(ref tile, ref edge);

                for (int s = 0; s < strips; ++s)
                {
                    var j = s * NR;
                    var cols = Math.Min(NR, N - j);
                    var inside = rows == MR && cols == NR;
                    if (inside)
                        tile.J = j;
                    else if (rows == MR)
                        //The last strip of a whole panel: no tile follows it in these rows
                        SetEdge(ref tile, ref edge);

                    Kernel(ref tile, ref Unsafe.Add(ref packedB, s * stride), K);
                    if (!inside)
                        WriteEdge(ref edge, c, i, j, rows, cols, false);
                }
            }
            ReturnPackedB(bBuffer);
        }

        //The per thread buffer for a packed block of A (MC x KC), followed by the tile
        //of C on an edge (MR x NR), both starting on a cache line
        private static double[] ThreadBuffer(out int offset)
        {
            var buffer = t_buffer;
            if (buffer is null)
            {
                buffer = GC.AllocateUninitializedArray<double>(MC * KC + MR * NR + 8, true);
                t_bufferOffset = AlignedOffset(buffer);
                t_buffer = buffer;
            }
            offset = t_bufferOffset;
            return buffer;
        }

        //The buffer for the packed B. The largest one so far (at most 8 MB) is kept for
        //the next product, because allocating and pinning a new one cost more than a
        //whole product of moderate size: 8x more for 1 x 256 x 1000. A product that
        //runs at the same time as another one allocates its own.
        private static PinnedBuffer RentPackedB(int size)
        {
            var buffer = Interlocked.Exchange(ref s_packedB, null);
            if (buffer is null || buffer.Size < size)
                buffer = new PinnedBuffer(Math.Max(size, 1 << 17));

            return buffer;
        }

        private static void ReturnPackedB(PinnedBuffer buffer)
        {
            var cached = Volatile.Read(ref s_packedB);
            if (cached is null || cached.Size < buffer.Size)
                Volatile.Write(ref s_packedB, buffer);
        }

        //The values of a row
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ref double Values(double[] row) => ref MemoryMarshal.GetArrayDataReference(row);

        //The tile reads the rows of a packed panel of A
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void SetPackedA(ref Tile t, [UnscopedRef] ref double panel)
        {
            t.A0 = ref panel;
            t.A1 = ref Unsafe.Add(ref panel, 1);
            if (MR > 2)
            {
                t.A2 = ref Unsafe.Add(ref panel, 2);
                t.A3 = ref Unsafe.Add(ref panel, 3);
                t.A4 = ref Unsafe.Add(ref panel, 4);
                t.A5 = ref Unsafe.Add(ref panel, 5);
            }
            if (MR > 6)
            {
                t.A6 = ref Unsafe.Add(ref panel, 6);
                t.A7 = ref Unsafe.Add(ref panel, 7);
            }
        }

        //The tile reads rows i to i + MR - 1 of A in place
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void SetStoredA(ref Tile t, double[][] a, int i)
        {
            t.A0 = ref Values(a[i]);
            t.A1 = ref Values(a[i + 1]);
            if (MR > 2)
            {
                t.A2 = ref Values(a[i + 2]);
                t.A3 = ref Values(a[i + 3]);
                t.A4 = ref Values(a[i + 4]);
                t.A5 = ref Values(a[i + 5]);
            }
            if (MR > 6)
            {
                t.A6 = ref Values(a[i + 6]);
                t.A7 = ref Values(a[i + 7]);
            }
        }

        //The tile reads the rows i to i + rows - 1 of A in place. The rows after the
        //last one of A repeat it: their results are not used.
        private static void SetA(ref Tile t, double[][] a, int i, int rows)
        {
            for (int r = 0; r < MR; ++r)
            {
                ref double values = ref Values(a[i + Math.Min(r, rows - 1)]);
                switch (r)
                {
                    case 0: t.A0 = ref values; break;
                    case 1: t.A1 = ref values; break;
                    case 2: t.A2 = ref values; break;
                    case 3: t.A3 = ref values; break;
                    case 4: t.A4 = ref values; break;
                    case 5: t.A5 = ref values; break;
                    case 6: t.A6 = ref values; break;
                    default: t.A7 = ref values; break;
                }
            }
        }

        //The tile is stored in rows i to i + MR - 1 of C
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void SetC(ref Tile t, double[][] c, int i)
        {
            t.C0 = ref Values(c[i]);
            t.C1 = ref Values(c[i + 1]);
            if (MR > 2)
            {
                t.C2 = ref Values(c[i + 2]);
                t.C3 = ref Values(c[i + 3]);
                t.C4 = ref Values(c[i + 4]);
                t.C5 = ref Values(c[i + 5]);
            }
            if (MR > 6)
            {
                t.C6 = ref Values(c[i + 6]);
                t.C7 = ref Values(c[i + 7]);
            }
        }

        //The tile is stored in the edge buffer
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void SetEdge(ref Tile t, [UnscopedRef] ref double edge)
        {
            t.J = 0;
            t.Add = false;
            t.C0 = ref edge;
            t.C1 = ref Unsafe.Add(ref edge, NR);
            if (MR > 2)
            {
                t.C2 = ref Unsafe.Add(ref edge, 2 * NR);
                t.C3 = ref Unsafe.Add(ref edge, 3 * NR);
                t.C4 = ref Unsafe.Add(ref edge, 4 * NR);
                t.C5 = ref Unsafe.Add(ref edge, 5 * NR);
            }
            if (MR > 6)
            {
                t.C6 = ref Unsafe.Add(ref edge, 6 * NR);
                t.C7 = ref Unsafe.Add(ref edge, 7 * NR);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Kernel(ref Tile t, ref double pb, int kc)
        {
            if (Avx512F.IsSupported)
                Kernel8x16(ref t, ref pb, kc);
            else if (Fma.IsSupported)
                Kernel6x8(ref t, ref pb, kc);
            else
                Kernel2x8(ref t, ref pb, kc);
        }

        //Writes rows 0 to rows - 1 and columns 0 to cols - 1 of the edge tile to the
        //rows of C from (i, j), or adds them
        private static void WriteEdge(ref double tile, double[][] c, int i, int j, int rows, int cols, bool add)
        {
            for (int r = 0; r < rows; ++r)
            {
                var values = MemoryMarshal.CreateReadOnlySpan(ref Unsafe.Add(ref tile, r * NR), cols);
                var dst = c[i + r].AsSpan(j, cols);
                if (add)
                    for (int t = 0; t < dst.Length; ++t)
                        dst[t] += values[t];
                else
                    values.CopyTo(dst);
            }
        }

        //Packs rows pc + k0 to pc + k1 - 1 of the ns strips of B (n columns) that start
        //at column j0. Row by row: each row of B is read in order, which the hardware
        //prefetches, and its pieces go to the strips, which are stride apart. Strip by
        //strip, the reads jumped from one row to the next, and each waited on L3: 4x
        //slower. The last strip of B is filled up with zeros.
        private static void PackB(double[][] b, int pc, int k0, int k1, int j0, int ns, int n, double[] packed, int offset, int stride)
        {
            ref double strip0 = ref packed[offset];
            //The strips that are NR whole columns of B
            var full = Math.Min(ns, (n - j0) / NR);
            for (int k = k0; k < k1; ++k)
            {
                var row = b[pc + k];
                ref double src = ref Unsafe.Add(ref Values(row), j0);
                ref double dst = ref Unsafe.Add(ref strip0, k * NR);
                var s = 0;
                for (; s < full; ++s)
                {
                    ref double from = ref Unsafe.Add(ref src, s * NR);
                    ref double to = ref Unsafe.Add(ref dst, s * stride);
                    if (Avx512F.IsSupported)
                    {
                        Vector512.LoadUnsafe(ref from).StoreUnsafe(ref to);
                        Vector512.LoadUnsafe(ref from, 8).StoreUnsafe(ref to, 8);
                    }
                    else
                    {
                        Vector256.LoadUnsafe(ref from).StoreUnsafe(ref to);
                        Vector256.LoadUnsafe(ref from, 4).StoreUnsafe(ref to, 4);
                    }
                }
                for (; s < ns; ++s)
                {
                    var col = j0 + s * NR;
                    var count = Math.Clamp(n - col, 0, NR);
                    var piece = MemoryMarshal.CreateSpan(ref Unsafe.Add(ref dst, s * stride), NR);
                    row.AsSpan(col, count).CopyTo(piece);
                    piece[count..].Clear();
                }
            }
        }

        //Packs rows i0 to i0 + rows - 1 and columns pc to pc + kc - 1 of A into panels
        //of MR rows, so the kernel reads the MR values it broadcasts in each k step
        //from one contiguous run. The last panel is filled up with rows of zeros.
        private static void PackA(double[][] a, int i0, int rows, int pc, int kc, ref double packed)
        {
            int mr = MR;
            //Row by row: each row of A is read in order and written to every MR-th slot
            //of its panel, which is small enough to stay in L1
            for (int i = 0, padded = RoundUp(rows, mr); i < padded; ++i)
            {
                ref double dst = ref Unsafe.Add(ref packed, i / mr * mr * kc + i % mr);
                int k = 0;
                if (i < rows)
                {
                    ref double src = ref Unsafe.Add(ref Values(a[i0 + i]), pc);
                    for (; k <= kc - 4; k += 4)
                    {
                        Unsafe.Add(ref dst, k * mr) = Unsafe.Add(ref src, k);
                        Unsafe.Add(ref dst, (k + 1) * mr) = Unsafe.Add(ref src, k + 1);
                        Unsafe.Add(ref dst, (k + 2) * mr) = Unsafe.Add(ref src, k + 2);
                        Unsafe.Add(ref dst, (k + 3) * mr) = Unsafe.Add(ref src, k + 3);
                    }
                    for (; k < kc; ++k)
                        Unsafe.Add(ref dst, k * mr) = Unsafe.Add(ref src, k);
                }
                for (; k < kc; ++k)
                    Unsafe.Add(ref dst, k * mr) = 0d;
            }
        }

        // AVX-512: 8 rows by two zmm. Each k step costs 2 loads of B and 8 broadcasts
        // of A for 16 FMAs.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Kernel8x16(ref Tile t, ref double pb, int kc)
        {
            Vector512<double> c00 = default, c01 = default, c10 = default, c11 = default;
            Vector512<double> c20 = default, c21 = default, c30 = default, c31 = default;
            Vector512<double> c40 = default, c41 = default, c50 = default, c51 = default;
            Vector512<double> c60 = default, c61 = default, c70 = default, c71 = default;
            ref double rA0 = ref t.A0;
            ref double rA1 = ref t.A1;
            ref double rA2 = ref t.A2;
            ref double rA3 = ref t.A3;
            ref double rA4 = ref t.A4;
            ref double rA5 = ref t.A5;
            ref double rA6 = ref t.A6;
            ref double rA7 = ref t.A7;
            nint aK = t.AK, ka = 0;
            ref double rB = ref pb;
            for (int k = 0; k < kc; ++k)
            {
                var b0 = Vector512.LoadUnsafe(ref rB);
                var b1 = Vector512.LoadUnsafe(ref rB, 8);
                var a = Vector512.Create(Unsafe.Add(ref rA0, ka));
                c00 = Avx512F.FusedMultiplyAdd(a, b0, c00);
                c01 = Avx512F.FusedMultiplyAdd(a, b1, c01);
                a = Vector512.Create(Unsafe.Add(ref rA1, ka));
                c10 = Avx512F.FusedMultiplyAdd(a, b0, c10);
                c11 = Avx512F.FusedMultiplyAdd(a, b1, c11);
                a = Vector512.Create(Unsafe.Add(ref rA2, ka));
                c20 = Avx512F.FusedMultiplyAdd(a, b0, c20);
                c21 = Avx512F.FusedMultiplyAdd(a, b1, c21);
                a = Vector512.Create(Unsafe.Add(ref rA3, ka));
                c30 = Avx512F.FusedMultiplyAdd(a, b0, c30);
                c31 = Avx512F.FusedMultiplyAdd(a, b1, c31);
                a = Vector512.Create(Unsafe.Add(ref rA4, ka));
                c40 = Avx512F.FusedMultiplyAdd(a, b0, c40);
                c41 = Avx512F.FusedMultiplyAdd(a, b1, c41);
                a = Vector512.Create(Unsafe.Add(ref rA5, ka));
                c50 = Avx512F.FusedMultiplyAdd(a, b0, c50);
                c51 = Avx512F.FusedMultiplyAdd(a, b1, c51);
                a = Vector512.Create(Unsafe.Add(ref rA6, ka));
                c60 = Avx512F.FusedMultiplyAdd(a, b0, c60);
                c61 = Avx512F.FusedMultiplyAdd(a, b1, c61);
                a = Vector512.Create(Unsafe.Add(ref rA7, ka));
                c70 = Avx512F.FusedMultiplyAdd(a, b0, c70);
                c71 = Avx512F.FusedMultiplyAdd(a, b1, c71);
                ka += aK;
                rB = ref Unsafe.Add(ref rB, NR);
            }
            nint j = t.J;
            //The first block of k stores the tile, the next ones add to it
            if (t.Add)
            {
                AddTo(ref Unsafe.Add(ref t.C0, j), c00, c01);
                AddTo(ref Unsafe.Add(ref t.C1, j), c10, c11);
                AddTo(ref Unsafe.Add(ref t.C2, j), c20, c21);
                AddTo(ref Unsafe.Add(ref t.C3, j), c30, c31);
                AddTo(ref Unsafe.Add(ref t.C4, j), c40, c41);
                AddTo(ref Unsafe.Add(ref t.C5, j), c50, c51);
                AddTo(ref Unsafe.Add(ref t.C6, j), c60, c61);
                AddTo(ref Unsafe.Add(ref t.C7, j), c70, c71);
            }
            else
            {
                Store(ref Unsafe.Add(ref t.C0, j), c00, c01);
                Store(ref Unsafe.Add(ref t.C1, j), c10, c11);
                Store(ref Unsafe.Add(ref t.C2, j), c20, c21);
                Store(ref Unsafe.Add(ref t.C3, j), c30, c31);
                Store(ref Unsafe.Add(ref t.C4, j), c40, c41);
                Store(ref Unsafe.Add(ref t.C5, j), c50, c51);
                Store(ref Unsafe.Add(ref t.C6, j), c60, c61);
                Store(ref Unsafe.Add(ref t.C7, j), c70, c71);
            }
        }

        // AVX2: 6 rows by two ymm. 12 accumulators, more than the 8 that two FMA ports
        // with a latency of 4 need, and with the two B vectors and the broadcast that
        // is 15 of the 16 ymm registers.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Kernel6x8(ref Tile t, ref double pb, int kc)
        {
            Vector256<double> c00 = default, c01 = default, c10 = default, c11 = default;
            Vector256<double> c20 = default, c21 = default, c30 = default, c31 = default;
            Vector256<double> c40 = default, c41 = default, c50 = default, c51 = default;
            ref double rA0 = ref t.A0;
            ref double rA1 = ref t.A1;
            ref double rA2 = ref t.A2;
            ref double rA3 = ref t.A3;
            ref double rA4 = ref t.A4;
            ref double rA5 = ref t.A5;
            nint aK = t.AK, ka = 0;
            ref double rB = ref pb;
            for (int k = 0; k < kc; ++k)
            {
                var b0 = Vector256.LoadUnsafe(ref rB);
                var b1 = Vector256.LoadUnsafe(ref rB, 4);
                var a = Vector256.Create(Unsafe.Add(ref rA0, ka));
                c00 = Fma.MultiplyAdd(a, b0, c00);
                c01 = Fma.MultiplyAdd(a, b1, c01);
                a = Vector256.Create(Unsafe.Add(ref rA1, ka));
                c10 = Fma.MultiplyAdd(a, b0, c10);
                c11 = Fma.MultiplyAdd(a, b1, c11);
                a = Vector256.Create(Unsafe.Add(ref rA2, ka));
                c20 = Fma.MultiplyAdd(a, b0, c20);
                c21 = Fma.MultiplyAdd(a, b1, c21);
                a = Vector256.Create(Unsafe.Add(ref rA3, ka));
                c30 = Fma.MultiplyAdd(a, b0, c30);
                c31 = Fma.MultiplyAdd(a, b1, c31);
                a = Vector256.Create(Unsafe.Add(ref rA4, ka));
                c40 = Fma.MultiplyAdd(a, b0, c40);
                c41 = Fma.MultiplyAdd(a, b1, c41);
                a = Vector256.Create(Unsafe.Add(ref rA5, ka));
                c50 = Fma.MultiplyAdd(a, b0, c50);
                c51 = Fma.MultiplyAdd(a, b1, c51);
                ka += aK;
                rB = ref Unsafe.Add(ref rB, NR);
            }
            nint j = t.J;
            //The first block of k stores the tile, the next ones add to it
            if (t.Add)
            {
                AddTo(ref Unsafe.Add(ref t.C0, j), c00, c01);
                AddTo(ref Unsafe.Add(ref t.C1, j), c10, c11);
                AddTo(ref Unsafe.Add(ref t.C2, j), c20, c21);
                AddTo(ref Unsafe.Add(ref t.C3, j), c30, c31);
                AddTo(ref Unsafe.Add(ref t.C4, j), c40, c41);
                AddTo(ref Unsafe.Add(ref t.C5, j), c50, c51);
            }
            else
            {
                Store(ref Unsafe.Add(ref t.C0, j), c00, c01);
                Store(ref Unsafe.Add(ref t.C1, j), c10, c11);
                Store(ref Unsafe.Add(ref t.C2, j), c20, c21);
                Store(ref Unsafe.Add(ref t.C3, j), c30, c31);
                Store(ref Unsafe.Add(ref t.C4, j), c40, c41);
                Store(ref Unsafe.Add(ref t.C5, j), c50, c51);
            }
        }

        // Portable, for CPUs without FMA (x64 without AVX2, ARM64): 2 rows by four
        // Vector128, 8 accumulators, which fits the 16 xmm registers of SSE2 together
        // with 4 B vectors and 2 broadcasts.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Kernel2x8(ref Tile t, ref double pb, int kc)
        {
            var c00 = Vector128<double>.Zero;
            var c01 = Vector128<double>.Zero;
            var c02 = Vector128<double>.Zero;
            var c03 = Vector128<double>.Zero;
            var c10 = Vector128<double>.Zero;
            var c11 = Vector128<double>.Zero;
            var c12 = Vector128<double>.Zero;
            var c13 = Vector128<double>.Zero;
            ref double rA0 = ref t.A0;
            ref double rA1 = ref t.A1;
            nint aK = t.AK, ka = 0;
            ref double rB = ref pb;
            for (int k = 0; k < kc; ++k)
            {
                var b0 = Vector128.LoadUnsafe(ref rB);
                var b1 = Vector128.LoadUnsafe(ref rB, 2);
                var b2 = Vector128.LoadUnsafe(ref rB, 4);
                var b3 = Vector128.LoadUnsafe(ref rB, 6);
                var a0 = Vector128.Create(Unsafe.Add(ref rA0, ka));
                var a1 = Vector128.Create(Unsafe.Add(ref rA1, ka));
                c00 = Vector128.MultiplyAddEstimate(a0, b0, c00);
                c01 = Vector128.MultiplyAddEstimate(a0, b1, c01);
                c02 = Vector128.MultiplyAddEstimate(a0, b2, c02);
                c03 = Vector128.MultiplyAddEstimate(a0, b3, c03);
                c10 = Vector128.MultiplyAddEstimate(a1, b0, c10);
                c11 = Vector128.MultiplyAddEstimate(a1, b1, c11);
                c12 = Vector128.MultiplyAddEstimate(a1, b2, c12);
                c13 = Vector128.MultiplyAddEstimate(a1, b3, c13);
                ka += aK;
                rB = ref Unsafe.Add(ref rB, NR);
            }
            nint j = t.J;
            //The first block of k stores the tile, the next ones add to it
            if (t.Add)
            {
                AddTo(ref Unsafe.Add(ref t.C0, j), c00, c01, c02, c03);
                AddTo(ref Unsafe.Add(ref t.C1, j), c10, c11, c12, c13);
            }
            else
            {
                Store(ref Unsafe.Add(ref t.C0, j), c00, c01, c02, c03);
                Store(ref Unsafe.Add(ref t.C1, j), c10, c11, c12, c13);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Store(ref double c, Vector512<double> v0, Vector512<double> v1)
        {
            v0.StoreUnsafe(ref c);
            v1.StoreUnsafe(ref c, 8);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void AddTo(ref double c, Vector512<double> v0, Vector512<double> v1)
        {
            (v0 + Vector512.LoadUnsafe(ref c)).StoreUnsafe(ref c);
            (v1 + Vector512.LoadUnsafe(ref c, 8)).StoreUnsafe(ref c, 8);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Store(ref double c, Vector256<double> v0, Vector256<double> v1)
        {
            v0.StoreUnsafe(ref c);
            v1.StoreUnsafe(ref c, 4);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void AddTo(ref double c, Vector256<double> v0, Vector256<double> v1)
        {
            (v0 + Vector256.LoadUnsafe(ref c)).StoreUnsafe(ref c);
            (v1 + Vector256.LoadUnsafe(ref c, 4)).StoreUnsafe(ref c, 4);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Store(ref double c, Vector128<double> v0, Vector128<double> v1,
            Vector128<double> v2, Vector128<double> v3)
        {
            v0.StoreUnsafe(ref c);
            v1.StoreUnsafe(ref c, 2);
            v2.StoreUnsafe(ref c, 4);
            v3.StoreUnsafe(ref c, 6);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void AddTo(ref double c, Vector128<double> v0, Vector128<double> v1,
            Vector128<double> v2, Vector128<double> v3)
        {
            (v0 + Vector128.LoadUnsafe(ref c)).StoreUnsafe(ref c);
            (v1 + Vector128.LoadUnsafe(ref c, 2)).StoreUnsafe(ref c, 2);
            (v2 + Vector128.LoadUnsafe(ref c, 4)).StoreUnsafe(ref c, 4);
            (v3 + Vector128.LoadUnsafe(ref c, 6)).StoreUnsafe(ref c, 6);
        }
    }
}
