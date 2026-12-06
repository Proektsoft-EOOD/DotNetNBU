#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>
#include <string.h>
#include <math.h>

// OpenBLAS (CBLAS interface) - declared here directly, so no cblas.h is needed.
// Link with libopenblas.dll from ../Matmul (the same DLL used by the C# project).
enum CBLAS_ORDER     { CblasRowMajor = 101, CblasColMajor = 102 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113 };

void cblas_dgemm(enum CBLAS_ORDER order,
                 enum CBLAS_TRANSPOSE transA, enum CBLAS_TRANSPOSE transB,
                 int m, int n, int k,
                 double alpha, const double *a, int lda,
                 const double *b, int ldb,
                 double beta, double *c, int ldc);
char *openblas_get_config(void);
int openblas_get_num_threads(void);

//Naive algorithm
void matmul_naive(double **A, double **B, double **C, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++){
            C[i][j] = 0.0;
            for (int k = 0; k < n; k++)
                C[i][j] += A[i][k] * B[k][j];
        }
}

//Swapped k and j loops to improve cache locality
void matmul_swapped(double **A, double **B, double **C, int n) {
    for (int i = 0; i < n; i++){
        for (int j = 0; j < n; j++) C[i][j] = 0.0;
        for (int k = 0; k < n; k++){
            double A_ik = A[i][k];
            for (int j = 0; j < n; j++)
                C[i][j] += A_ik * B[k][j];
        }
    }
}

//Parallel + SIMD (AVX-512)
void matmul_omp_simd(double **A, double **B, double **C, int n) {
    int vectorSize = 8;  // AVX-512: 512-bit = 8 doubles
    int jVecMax = n / vectorSize * vectorSize;

    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) C[i][j] = 0.0;
        for (int k = 0; k < n; k++) {
            double A_ik = A[i][k];
            __m512d va = _mm512_set1_pd(A_ik);

            int j;
            for (j = 0; j < jVecMax; j += vectorSize) {
                __m512d vb = _mm512_loadu_pd(&B[k][j]);
                __m512d vc = _mm512_loadu_pd(&C[i][j]);
                vc = _mm512_fmadd_pd(va, vb, vc);
                _mm512_storeu_pd(&C[i][j], vc);
            }
            for (; j < n; j++)
                C[i][j] += A_ik * B[k][j];
        }
    }
}

//Parallel + SIMD + pointers (AVX-512) - Pointer version
void matmul_omp_simd_pointers(double **A, double **B, double **C, int n) {
    int vectorSize = 8;  // AVX-512: 512-bit = 8 doubles
    int jVecMax = n / vectorSize * vectorSize;

    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        double *Ci = *(C + i);
        double *Ai = *(A + i);

        // Zero out row i of C
        double *Cij = Ci;
        for (int j = 0; j < n; j++) {
            *Cij++ = 0.0;
        }
        for (int k = 0; k < n; k++) {
            double *Bk = *(B + k);
            double A_ik = *(Ai + k);
            __m512d va = _mm512_set1_pd(A_ik);
            double *Bkj = Bk;
            Cij = Ci;

            int j;
            for (j = 0; j < jVecMax; j += vectorSize) {
                __m512d vb = _mm512_loadu_pd(Bkj);
                __m512d vc = _mm512_loadu_pd(Cij);
                vc = _mm512_fmadd_pd(va, vb, vc);
                _mm512_storeu_pd(Cij, vc);
                Bkj += vectorSize;
                Cij += vectorSize;
            }

            // Handle remainder
            for (; j < n; j++) {
                *Cij += A_ik * (*Bkj);
                Cij++;
                Bkj++;
            }
        }
    }
}

void matmul_openblas(double **A, double **B, double **C, int n) {
    size_t rowBytes = (size_t)n * sizeof(double);
    double *a = malloc(rowBytes * n);
    double *b = malloc(rowBytes * n);
    double *c = malloc(rowBytes * n);

    for (int i = 0; i < n; i++) {
        memcpy(a + (size_t)i * n, A[i], rowBytes);
        memcpy(b + (size_t)i * n, B[i], rowBytes);
    }

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                n, n, n,
                1.0, a, n,
                b, n,
                0.0, c, n);

    for (int i = 0; i < n; i++)
        memcpy(C[i], c + (size_t)i * n, rowBytes);

    free(a);
    free(b);
    free(c);
}

double max_abs_diff(double **X, double **Y, int n) {
    double d = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double e = fabs(X[i][j] - Y[i][j]);
            if (e > d) d = e;
        }
    return d;
}

double **alloc_matrix(int n) {
    double **M = malloc(n * sizeof(double *));
    for (int i = 0; i < n; i++)
        M[i] = malloc(n * sizeof(double));
    return M;
}

void free_matrix(double **M, int n) {
    for (int i = 0; i < n; i++)
        free(M[i]);
    free(M);
}

int main() {
    printf("OpenBLAS: %s, %d threads\n", openblas_get_config(), openblas_get_num_threads());
    for (int k = 0; k < 5; k++) {
        int n;
        printf("\nMatrix size: ");
        scanf("%d", &n);
		if(n == 0) break;
        // printf("\nCalculating, please wait...\n");

        double **A = alloc_matrix(n);
        double **B = alloc_matrix(n);

        // Initialize A and B with random values
        srand(0);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                A[i][j] = (double)rand() / RAND_MAX;
                B[i][j] = (double)rand() / RAND_MAX;
            }

        clock_t start, end;
        double elapsed;

        if (n < 3000)
        {
            start = clock();
            double **C1 = alloc_matrix(n);
            matmul_naive(A, B, C1, n);
            end = clock();
            elapsed = (double)(end - start) * 1000 / CLOCKS_PER_SEC;
            printf("Naive matrix multiplication:          %.2f ms\n", elapsed);
            free_matrix(C1, n);
        }

        start = clock();
        double **C2 = alloc_matrix(n);
        matmul_swapped(A, B, C2, n);
        end = clock();
        elapsed = (double)(end - start) * 1000 / CLOCKS_PER_SEC;
        printf("Cache-friendly multiplication:        %.2f ms\n", elapsed);
        free_matrix(C2, n);

        start = clock();
        double **C3 = alloc_matrix(n);
        matmul_omp_simd(A, B, C3, n);
        end = clock();
        elapsed = (double)(end - start) * 1000 / CLOCKS_PER_SEC;
        printf("Parallel SIMD multiplication:         %.2f ms\n", elapsed);
        free_matrix(C3, n);

        start = clock();
        double **C4 = alloc_matrix(n);
        matmul_omp_simd_pointers(A, B, C4, n);
        end = clock();
        elapsed = (double)(end - start) * 1000 / CLOCKS_PER_SEC;
        printf("Parallel SIMD with pointers:          %.2f ms\n", elapsed);

        double **C5 = alloc_matrix(n);
        start = clock();
        matmul_openblas(A, B, C5, n);
        end = clock();
        elapsed = (double)(end - start) * 1000 / CLOCKS_PER_SEC;
        printf("OpenBLAS cblas_dgemm:                 %.2f ms (max diff %.2e)\n",
        elapsed, max_abs_diff(C4, C5, n)); // compare with C4 before freeing it
        free_matrix(C4, n);
        free_matrix(C5, n);
        free_matrix(A, n);
        free_matrix(B, n);
    }
    system("pause");
    return 0;
}
