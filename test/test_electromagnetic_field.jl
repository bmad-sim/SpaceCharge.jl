using AtomicAndPhysicalConstants: C_LIGHT

function run_electromagnetic_field_tests(backend=CPU())
    @testset "Electromagnetic gather on $backend" begin
        for T in (Float32, Float64), method in (:direct, :potential_fd)
            gamma = T(2)
            beta = sqrt(1 - inv(gamma)^2)
            h = T(1/512)
            bounds = ((-4h, -4h, zero(T)), (4h, 4h, 8h))
            x, y, z, q = map(a -> test_array(backend, a), (T[0], T[0], T[4h], T[-1e-12]))
            xp, yp, zp = map(a -> test_array(backend, a),
                (T[3h, 1.5h, NaN], T[-2h, .5h, NaN], T[0, 3.5h, NaN]))
            mask = test_array(backend, Bool[true, true, false])
            output = ntuple(_ -> similar(xp), 6)
            electric = ntuple(_ -> similar(xp), 3)
            free = FFTIGF((9, 9, 9); T, backend, field_method=method, fft_flags=FFTW.ESTIMATE)
            cathode = FFTIGF((9, 9, 9); T, backend, field_method=method,
                              at_cathode=true, fft_flags=FFTW.ESTIMATE)
            solve!(free, x, y, z, q, gamma; bounds)
            solve!(cathode, x, y, z, q, gamma; bounds)

            field!(output..., free, xp, yp, zp, beta; mask)
            free_field = map(Array, output)
            scale = beta / T(C_LIGHT)
            @test free_field[4] ≈ -scale * free_field[2]
            @test free_field[5] ≈ scale * free_field[1]
            @test all(iszero, free_field[6])

            field!(electric..., cathode, xp, yp, zp; mask)
            @test field!(output..., cathode, xp, yp, zp, beta; mask) === output
            result = map(Array, output)
            @test result[1:3] == map(Array, electric)
            @test all(iszero, last.(result))
            @test all(iszero, result[6])
            tol = T === Float32 ? 3e-4 : 5e-10
            # Tangential E cancels and tangential B doubles at the plane, up to
            # discretization and cancellation in the integrated Green kernels.
            plane_tol = 0.02
            @test abs(result[1][1]) <= plane_tol * abs(free_field[1][1])
            @test abs(result[2][1]) <= plane_tol * abs(free_field[2][1])
            @test result[3][1] > 0
            @test result[4][1] ≈ -2scale * free_field[2][1] rtol=plane_tol
            @test result[5][1] ≈ 2scale * free_field[1][1] rtol=plane_tol
            @test result[5][1] < 0
            # Away from the plane the complete transverse gather still subtracts
            # the image; the midpoint probe also exercises all eight corners.
            @test result[4][2] ≈ -scale * (2free_field[2][2] - result[2][2]) rtol=tol
            @test result[5][2] ≈ scale * (2free_field[1][2] - result[1][2]) rtol=tol
            @test unsafe_field!(output..., cathode, xp, yp, zp, -beta; mask) === output
            reversed = map(Array, output)
            @test reversed[1:3] == result[1:3]
            @test reversed[4:6] == map(-, result[4:6])

            # The real transverse channels must be overwritten on the next solve.
            solve!(cathode, x, y, z, -q, gamma; bounds)
            field!(output..., cathode, xp, yp, zp, beta; mask)
            @test all(isapprox(a, -b; rtol=tol) for (a, b) in zip(map(Array,output), result))
        end
    end
end
